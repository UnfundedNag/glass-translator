package com.nickjohnson.g2translator.core

import com.nickjohnson.g2translator.core.mt.LangId
import com.nickjohnson.g2translator.core.mt.LangId.Lang
import com.nickjohnson.g2translator.core.mt.MarianTranslator
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.update

data class Utterance(
  val id: Long,
  val source: Source,
  val text: String,
  val translation: String,
  val from: Lang,
  val to: Lang,
  val audience: Audience,
  val timing: Timing?,
  /** glasses minus phone loudness over this utterance (dB); null if only one mic was live */
  val levelDiffDb: Double? = null,
  /** who said it ("Ana", "Me", "A"), null = unknown / no voice model */
  val speaker: String? = null,
)

/** Live (still talking) transcript + translation of the complete sentences so far. */
data class Interim(val id: Long, val source: Source, val text: String, val translation: String, val speaker: String? = null)

/** Recording a voice: [seconds] of [target] heard so far on [source]. */
data class EnrollState(val name: String, val source: Source, val seconds: Float, val target: Float)

data class PipelineState(
  val mode: Mode = Mode.Single(Direction.EN_PT),
  val engine: String = "",
  val translator: String = NoTranslation.name,
  val clients: Int = 0,
  /** sources that delivered audio in the last [LIVE_MS] */
  val liveSources: Set<Source> = emptySet(),
  /** bytes/s of PCM per source over the last second (sanity check: 32000 = 16 kHz s16 mono) */
  val inputBytesPerSec: Map<Source, Int> = emptyMap(),
  val partials: Map<Source, String> = emptyMap(),
  val history: List<Utterance> = emptyList(),
  /** conversation mode: second copies of a sentence (heard by both mics) dropped by content */
  val droppedCrossTalk: Int = 0,
  /** loudest 50 ms in the last ~second per source, dBFS (-90 = silence); proves a mic really delivers audio */
  val levelsDb: Map<Source, Int> = emptyMap(),
  /** what the glasses client says about its mic ("on", "failed", ...), null = never reported */
  val glassesMic: String? = null,
  /** streaming: current interim per audience (who will read it) */
  val interims: Map<Audience, Interim> = emptyMap(),
  /** lens shows the original text under each translation (off = translations only, saves space) */
  val lensOriginal: Boolean = false,
  /** Android thermal status (PowerManager.THERMAL_STATUS_*): 0 none, 1 light, 2 moderate, 3 severe, ... */
  val thermal: Int = 0,
  /** noise-removal model in use ("off" = none); runs per mic before the pipeline thread */
  val denoiser: String = "off",
  /** voice model for "who is talking" ("off" = none) */
  val voiceModel: String = "off",
  /** send speaker labels to the lens */
  val speakerLabels: Boolean = true,
  /** lens shows only this saved voice (null = everyone) */
  val focus: String? = null,
  /** a voice is being recorded */
  val enrolling: EnrollState? = null,
  /** lines kept off the lens by [focus] / dropped as noise, this session (shown in the app) */
  val hiddenByFocus: Int = 0,
  val droppedAsNoise: Int = 0,
)

/**
 * Owns engine + translators on ONE worker thread: audio from any source, control calls and model loads are queued
 * there, so native code never sees concurrent calls. Flow per utterance: engine transcript -> [Router] (direction,
 * audience, cross-talk) -> translation -> [state] (UI) + [outputs] (WebSocket clients).
 */
class Pipeline(
  private var engine: Engine,
  initial: Mode = Mode.Single(Direction.EN_PT),
  private val clock: () -> Long = System::nanoTime,
  /** diagnostics log (routing decisions; never transcript text) */
  private val log: (String) -> Unit = {},
) {
  private val worker = Executors.newSingleThreadExecutor { r -> Thread(r, "pipeline").apply { isDaemon = true } }
  private val _state = MutableStateFlow(PipelineState(mode = initial, engine = engine.name))
  val state: StateFlow<PipelineState> = _state
  private var translators: Translators = NoTranslation

  /** Sees every raw audio chunk before the engine (the "Record 30 s" noise sample); pipeline thread. */
  @Volatile var tap: ((Source, ShortArray, Long) -> Unit)? = null

  /** Receives every message that WebSocket clients should see. */
  @Volatile var outputs: (ServerMessage) -> Unit = {}

  private val byteCounters = mutableMapOf<Source, Int>()
  private var counterWindowStart = clock()
  private val lastAudioAt = HashMap<Source, Long>()
  private val peakDb = HashMap<Source, Int>()
  private val dedupe = Dedupe()
  /** per-sentence translation cache: interim decodes repeat the same sentences; the final reuses them too */
  private val mtCache = object : LinkedHashMap<String, String>(256, 0.75f, true) {
    override fun removeEldestEntry(eldest: MutableMap.MutableEntry<String, String>?) = size > 300
  }
  /** interim route decided per (epoch, source, engine id), see onPartialTranscript */
  private val interimRoutes = object : LinkedHashMap<Triple<Int, Source, Long>, Route>() {
    override fun removeEldestEntry(eldest: MutableMap.MutableEntry<Triple<Int, Source, Long>, Route>?) = size > 50
  }

  /** interims in a row whose language contradicted the route, per utterance (a switch needs [SWITCH_CONFIRM]) */
  private val contradictions = object : LinkedHashMap<Triple<Int, Source, Long>, Int>() {
    override fun removeEldestEntry(eldest: MutableMap.MutableEntry<Triple<Int, Source, Long>, Int>?) = size > 50
  }
  /** route of each source's last final: the rest of a cut utterance (same speaker) starts with it */
  private val lastFinalRoute = HashMap<Source, Route>()
  /** run-on interims: (length, translation) of the last one translated, so it is redone only after real growth */
  private val runOnMt = object : LinkedHashMap<Triple<Int, Source, Long>, Pair<Int, String>>() {
    override fun removeEldestEntry(eldest: MutableMap.MutableEntry<Triple<Int, Source, Long>, Pair<Int, String>>?) = size > 20
  }

  private fun isHot() = _state.value.thermal >= HOT_THERMAL

  /** which mic currently "owns" the interim of each audience (both mics stream the same speech) */
  private val interimOwner = HashMap<Audience, Pair<Source, Long>>()

  // ---- who is talking (0.4.7) ----------------------------------------------------------------------------------
  private var embedder: VoiceEmbedder? = null
  private var embedderFailed = false
  private val tracker = SpeakerTracker()
  private var enrollment: Enrollment? = null
  private var lastIdentifyNs = 0L
  /** called (pipeline thread) with the new voice when a recording finishes; the app saves it */
  @Volatile var onEnrolled: (VoiceProfile) -> Unit = {}
  /** speaker per utterance (epoch, source, engine id) */
  private val speakerOf = object : LinkedHashMap<Triple<Int, Source, Long>, SpeakerMatch>() {
    override fun removeEldestEntry(eldest: MutableMap.MutableEntry<Triple<Int, Source, Long>, SpeakerMatch>?) = size > 50
  }
  /** last identified speaker per mic: the rest of a cut utterance that is too short to tell inherits it */
  private val lastSpeaker = HashMap<Source, SpeakerMatch>()

  /**
   * Who is speaking in this utterance (null = no voice model, or too short to tell yet). Interims: decided once, on
   * the first piece >= [SpeakerTracker.MIN_SEC] (retried while unknown); finals: re-checked on the whole utterance.
   * One voiceprint costs tens of ms on this thread, so never per audio chunk.
   */
  private fun speakerFor(key: Triple<Int, Source, Long>, source: Source, audio: FloatArray?, final: Boolean, continued: Boolean): SpeakerMatch? {
    val emb = embedder ?: return null
    val cached = speakerOf[key]
    if (audio == null || (!final && cached?.label != null)) return cached
    val sec = audio.size.toFloat() / SAMPLE_RATE
    if (sec < SpeakerTracker.MIN_SEC) return cached ?: lastSpeaker[source]?.takeIf { continued }
    val now = clock()
    if (lastIdentifyNs != 0L && now - lastIdentifyNs > SESSION_GAP_NS) {
      tracker.resetSession()
      log("speakers: new session (quiet for ${SESSION_GAP_NS / 60_000_000_000} min), letters start again at A")
    }
    lastIdentifyNs = now
    val m = try {
      tracker.identify(emb.embed(audio), sec)
    } catch (e: Exception) {
      if (!embedderFailed) log("voice model failed: $e")
      embedderFailed = true
      return cached
    }
    val result = if (m.label == null && continued) lastSpeaker[source] ?: m else m
    speakerOf[key] = result
    if (result.label != null) lastSpeaker[source] = result
    if (final) {
      log("speaker ${source.wire}#${seqFor(source, key.third)} -> ${result.logLabel(tracker.profiles)} (score ${"%.2f".format(m.score)}, " +
        "${"%.1f".format(sec)} s) in ${(clock() - now) / 1_000_000} ms")
    }
    return result
  }

  /** label for clients: saved voices always, letters only once two voices were heard (one voice needs no label) */
  private fun shownLabel(m: SpeakerMatch?): String? {
    if (!_state.value.speakerLabels || m?.label == null) return null
    return if (m.profile != null || tracker.sessionVoices >= 2) m.label else null
  }

  /** "lens shows only <name>": lines for the lens (or both screens) from anyone else are kept off it */
  private fun hiddenByFocus(audience: Audience, m: SpeakerMatch?): Boolean {
    val f = _state.value.focus ?: return false
    return audience != Audience.PHONE && m?.profile?.name != f
  }

  /** take the live line of [audiences] off client screens (its utterance was dropped or hidden) */
  private fun clearLive(n: Long, source: Source, audiences: Collection<Audience>) {
    for (a in audiences) outputs(PartialMessage(n, "", source.wire, "", a.wire))
  }

  /**
   * Conversation mode with saved voices: the wearer's own voice ([VoiceProfile.me]) goes to the PHONE (for the other
   * person), any other saved voice to the LENS; the language only decides what to translate from. Unknown voices
   * keep the language rule ([Router]).
   */
  private fun speakerRoute(mode: Mode.Conversation, m: SpeakerMatch?, text: String): Route? {
    val p = m?.profile ?: return null
    val audience = if (p.me) Audience.PHONE else Audience.LENS
    val from = LangId.detect(text) ?: if (p.me) mode.mine else mode.theirs
    return Route(from, if (audience == Audience.LENS) mode.mine else mode.theirs, audience)
  }

  private fun translateCached(from: Lang, to: Lang, text: String): String {
    if (from == to) return text
    return MarianTranslator.splitSentences(text).joinToString(" ") { s ->
      val key = "${from.name}>${to.name}|$s"
      mtCache[key] ?: translators.translate(from, to, s).also { mtCache[key] = it }
    }
  }
  /**
   * Conversation mode: which screen an interim goes to (null = not decided yet, show nothing).
   * - 0.4.0 car test: early interims are a few noisy words and LangId flipped en/pt between updates, so the route is
   *   decided once (>= [MIN_ROUTE_WORDS] words with a clear language) and then kept.
   * - 0.4.3 restaurant log: a wrong early decision sent a whole utterance's live text to the phone and the lens showed
   *   nothing new for ~6 s. Now [SWITCH_CONFIRM] interims in a row that clearly say the other language
   *   (>= [SWITCH_WORDS] words) move it, and the rest of a cut utterance starts with the previous piece's route.
   * Logged without text: "route", "route switch" and "route final ... live text had gone to" lines.
   */
  private fun interimRoute(mode: Mode.Conversation, key: Triple<Int, Source, Long>, source: Source, id: Long, text: String, words: Int, continued: Boolean): Route? {
    val detected = LangId.detect(text)
    var sticky = interimRoutes[key]
    if (sticky == null && continued) {
      sticky = lastFinalRoute[source]?.also {
        interimRoutes[key] = it
        log("route ${source.wire}#${seqFor(source, id)} -> ${it.audience.wire} (rest of a cut utterance)")
      }
    }
    if (sticky == null) {
      if (words < MIN_ROUTE_WORDS || (detected == null && words < FALLBACK_ROUTE_WORDS)) return null
      val r = Router.route(mode, source, text)
      interimRoutes[key] = r
      log("route ${source.wire}#${seqFor(source, id)} -> ${r.audience.wire} (${detected?.name?.lowercase() ?: "mic"}, $words words)")
      return r
    }
    if (detected == null || detected == sticky.from || words < SWITCH_WORDS) {
      contradictions.remove(key)
      return sticky
    }
    val c = (contradictions[key] ?: 0) + 1
    if (c < SWITCH_CONFIRM) {
      contradictions[key] = c
      return sticky
    }
    contradictions.remove(key)
    val r = Router.forLang(mode, detected)
    interimRoutes[key] = r
    val n = seqFor(source, id)
    // take the stale live text off the screen it wrongly went to
    interimOwner.remove(sticky.audience)
    _state.update { s -> s.copy(interims = s.interims - sticky.audience) }
    outputs(PartialMessage(n, "", source.wire, "", sticky.audience.wire))
    log("route switch ${source.wire}#$n ${sticky.audience.wire} -> ${r.audience.wire} (${detected.name.lowercase()}, $words words)")
    return r
  }

  /** (arrival time ns, mean square of the chunk) per source, last [HISTORY_MS]: to compare an utterance on both mics */
  private val energy = HashMap<Source, ArrayDeque<Pair<Long, Double>>>()

  private fun recordEnergy(source: Source, samples: ShortArray, now: Long) {
    var sum = 0.0
    for (s in samples) sum += s.toDouble() * s
    val q = energy.getOrPut(source) { ArrayDeque() }
    q.addLast(now to (if (samples.isEmpty()) 0.0 else sum / samples.size))
    while (q.isNotEmpty() && now - q.first().first > HISTORY_MS * 1_000_000) q.removeFirst()
  }

  /** Mean loudness of each mic over [startNs, endNs]; glasses minus phone in dB, null unless both mics have data. */
  fun levelDiffDb(startNs: Long, endNs: Long): Double? {
    fun meanDb(s: Source): Double? {
      val xs = energy[s]?.filter { it.first in startNs..endNs }?.map { it.second } ?: return null
      if (xs.isEmpty()) return null
      return 10 * Math.log10(maxOf(xs.average(), 1e-3))
    }
    val g = meanDb(Source.GLASSES_WS) ?: return null
    val p = meanDb(Source.PHONE_MIC) ?: return null
    return g - p
  }

  /*
   * Utterance numbers seen by the UI and WebSocket clients come from HERE, never from the engine. Engines count from 1
   * each (and per source), so after a model switch or a 15 s force-cut engine ids repeat, and a repeated id as a
   * LazyColumn key crashed the app (0.2.0, CRASH_JAVA x2). One number per (epoch, source, engine id) until that
   * utterance's transcript; anything after gets a new number.
   */
  private var seq = 0L
  private var epoch = 0
  private val openKeys = HashMap<Source, Pair<Int, Long>>()
  private val openSeq = HashMap<Source, Long>()

  private fun seqFor(source: Source, engineId: Long): Long {
    val key = epoch to engineId
    if (openKeys[source] != key) {
      openKeys[source] = key
      openSeq[source] = ++seq
    }
    return openSeq.getValue(source)
  }

  private val listener = object : EngineListener {
    override fun backlogMs() = backlogNs / 1_000_000
    override fun hot() = isHot()

    override fun onPartialTranscript(source: Source, id: Long, text: String, continued: Boolean, audio: FloatArray?) {
      if (engine.placeholder || NoiseGuard.onlyFillers(text)) return
      val st = _state.value
      val key = Triple(epoch, source, id)
      val words = text.split(Regex("\\s+")).count { it.isNotBlank() }
      val spk = speakerFor(key, source, audio, final = false, continued = continued)
      val route = when (val mode = st.mode) {
        is Mode.Single -> Router.route(mode, source, text).copy(audience = Audience.BOTH)
        is Mode.Conversation -> speakerRoute(mode, spk, text)?.also { r ->
          val old = interimRoutes[key]
          if (old != null && old.audience != r.audience) {
            interimOwner.remove(old.audience)
            _state.update { s -> s.copy(interims = s.interims - old.audience) }
            clearLive(seqFor(source, id), source, listOf(old.audience))
            log("route switch ${source.wire}#${seqFor(source, id)} ${old.audience.wire} -> ${r.audience.wire} (voice)")
          }
          interimRoutes[key] = r
        } ?: interimRoute(mode, key, source, id, text, words, continued) ?: return
      }
      val now = clock()
      val owner = interimOwner[route.audience]
      if (owner != null && owner.first != source && now - owner.second < INTERIM_OWNER_NS) return
      interimOwner[route.audience] = source to now
      // translate complete sentences only (Parakeet punctuates, and the cache makes repeats free); a long run-on
      // without a full stop gets translated whole so nobody waits for the speaker to breathe, but only again after it
      // grew by [RUN_ON_STEP_CHARS] (x2 when the phone is hot): 0.4.3 spent about half its CPU on interim MT
      val sentences = MarianTranslator.splitSentences(text)
      val done = sentences.filter { it.last() in ".!?…" }
      val tail = sentences.size > done.size
      val mt = try {
        when {
          done.isNotEmpty() -> translateCached(route.from, route.to, done.joinToString(" "))
          text.length >= RUN_ON_CHARS -> {
            val last = runOnMt[key]
            val step = if (isHot()) RUN_ON_STEP_CHARS * 2 else RUN_ON_STEP_CHARS
            if (last != null && text.length - last.first < step) last.second
            else translators.translate(route.from, route.to, text).also { runOnMt[key] = text.length to it }
          }
          else -> ""
        }
      } catch (e: Exception) {
        ""
      }
      val translation = (mt + if (tail && done.isNotEmpty()) " …" else if (mt.isEmpty()) "…" else "").trim()
      val n = seqFor(source, id)
      val label = shownLabel(spk)
      _state.update { it.copy(interims = it.interims + (route.audience to Interim(n, source, text, translation, spk?.label))) }
      if (!hiddenByFocus(route.audience, spk)) outputs(PartialMessage(n, text, source.wire, translation, route.audience.wire, label))
    }

    override fun onPartial(source: Source, id: Long, text: String) {
      val n = seqFor(source, id)
      _state.update { it.copy(partials = it.partials + (source to text)) }
      // "… listening" progress: with a focus, only once this utterance is known to be that voice
      if (hiddenByFocus(Audience.BOTH, speakerOf[Triple(epoch, source, id)])) return
      outputs(PartialMessage(n, text, source.wire))
    }

    override fun onTranscript(source: Source, id: Long, text: String, eosNs: Long, textNs: Long, audioMs: Long, audio: FloatArray?) {
      val n = seqFor(source, id)
      val key = Triple(epoch, source, id)
      openKeys.remove(source)
      _state.update { it.copy(partials = it.partials - source) }
      // this mic's utterance ended: release its interim slot(s)
      val liveOn = interimOwner.filterValues { it.first == source }.keys.toList()
      interimOwner.entries.removeAll { it.value.first == source }
      _state.update { s -> s.copy(interims = s.interims.filterValues { it.source != source }) }
      if (!engine.placeholder && NoiseGuard.isNoise(text, audioMs)) {
        log("dropped as noise ${source.wire}#$n: ${NoiseGuard.words(text).size} words in $audioMs ms")
        _state.update { it.copy(droppedAsNoise = it.droppedAsNoise + 1) }
        clearLive(n, source, liveOn)
        return
      }
      enrollment?.let { en -> if (en.source == source && audio != null && !engine.placeholder) enrollStep(en, audio) }
      val spk = if (engine.placeholder) null else speakerFor(key, source, audio, final = true, continued = false)
      val st = _state.value
      // 0.3.0 bug: a stub "[utterance 0.5 s]" (while Parakeet was loading) got translated and shown on the lens panel.
      // Placeholder transcripts are listed for debugging only: no translation, no conversation audience.
      // still measured + shown per card (glasses minus phone dB) for analysis, but no longer used for routing
      val diff = levelDiffDb(eosNs - audioMs * 1_000_000 - 300_000_000, eosNs + 300_000_000)
      val mode = st.mode
      val routed = (if (mode is Mode.Conversation) speakerRoute(mode, spk, text) else null) ?: Router.route(mode, source, text)
      val route = if (engine.placeholder) routed.copy(audience = Audience.BOTH) else routed
      if (st.mode is Mode.Conversation && !engine.placeholder && dedupe.isDuplicate(source, text, clock())) {
        _state.update { it.copy(droppedCrossTalk = it.droppedCrossTalk + 1) }
        return
      }
      if (st.mode is Mode.Conversation && !engine.placeholder) {
        lastFinalRoute[source] = route
        interimRoutes[Triple(epoch, source, id)]?.let {
          if (it.audience != route.audience) log("route final ${source.wire}#$n -> ${route.audience.wire}, live text had gone to ${it.audience.wire}")
        }
      }
      val mtStart = clock()
      val translation = if (engine.placeholder) "(no speech model loaded)" else if (route.from == route.to) text else try {
        translateCached(route.from, route.to, text)
      } catch (e: Exception) {
        "(translation failed: ${e.message?.take(80)})"
      }
      val done = clock()
      val timing = Timing(
        eosToTextMs = (textNs - eosNs) / 1_000_000,
        textToMtMs = (done - mtStart) / 1_000_000,
        totalMs = (done - eosNs) / 1_000_000,
        audioMs = audioMs,
      )
      val u = Utterance(n, source, text, translation, route.from, route.to, route.audience, timing, diff, spk?.label)
      _state.update { it.copy(history = (it.history + u).takeLast(50)) }
      if (hiddenByFocus(route.audience, spk)) {
        _state.update { it.copy(hiddenByFocus = it.hiddenByFocus + 1) }
        clearLive(n, source, liveOn)
        return
      }
      outputs(
        FinalMessage(
          n, text, translation, timing,
          source = source.wire, from = route.from.wire, to = route.to.wire, audience = route.audience.wire,
          speaker = shownLabel(spk),
        ),
      )
    }
  }

  init {
    worker.execute { engine.configure(sttLanguage(initial)) }
  }

  /** Whisper needs the spoken language up front; in conversation mode both languages occur, so it must detect. */
  private fun sttLanguage(mode: Mode): String? = when (mode) {
    is Mode.Single -> if (mode.direction.fromLang == Lang.EN) "en" else "pt"
    is Mode.Conversation -> null
  }

  /** How long the last audio chunk waited in the worker queue: > 0 means we are behind real time. */
  @Volatile var backlogNs = 0L
    private set

  @Volatile private var denoise: DenoiseStage? = null

  /** Any thread. Raw audio goes to [tap] (the 30 s recorder), then through noise removal if on, then the worker. */
  fun accept(source: Source, samples: ShortArray) {
    val queued = clock()
    tap?.invoke(source, samples, queued)
    val d = denoise
    if (d != null) d.submit(source, samples, queued) else worker.execute { acceptNow(source, samples, queued) }
  }

  /**
   * Noise removal on (one [Denoiser] per mic, each on its own thread, see [DenoiseStage]) or off (null).
   * [label] names it in the state/log before the first denoiser is built.
   */
  /** skip the noise model in quiet stretches (0.5.2); read by the next [setDenoiser] */
  @Volatile var quietGate = false

  fun setDenoiser(label: String?, fallback: (() -> Denoiser)? = null, make: (() -> Denoiser)?) {
    val old = denoise
    denoise = make?.let {
      DenoiseStage(it, sink = { s, x, q -> worker.execute { acceptNow(s, x, q) } }, log = log, clock = clock, quietGate = quietGate, fallback = fallback)
    }
    old?.close()
    _state.update { it.copy(denoiser = if (make == null) "off" else label ?: "on") }
  }

  /** the lighter model noise removal switched to because the chosen one was too slow (null = none) */
  fun denoiseFellBackTo(): String? = denoise?.fellBackTo

  /** Voice model for "who is talking" on (built on the worker thread) or off (null). */
  fun setVoiceModel(label: String?, make: (() -> VoiceEmbedder)?) = worker.execute {
    embedder?.close()
    embedder = null
    embedderFailed = false
    if (make != null) {
      embedder = try {
        make()
      } catch (t: Throwable) {
        log("voice model failed to load: $t")
        null
      }
    }
    if (embedder == null) enrollment = null
    _state.update { it.copy(voiceModel = if (embedder == null) "off" else label ?: "on", enrolling = if (embedder == null) null else it.enrolling) }
  }

  /** The saved voices (names + voiceprints, from the app's private storage). */
  fun setVoices(profiles: List<VoiceProfile>) = worker.execute {
    tracker.setProfiles(profiles)
    if (_state.value.focus != null && profiles.none { it.name == _state.value.focus }) _state.update { it.copy(focus = null) }
  }

  /**
   * Record a voice from the next [targetSec] s of speech on [source] (the person should talk alone, e.g. read
   * something aloud). Ends by itself and hands the result to [onEnrolled].
   */
  fun startEnrollment(name: String, me: Boolean, source: Source, targetSec: Float = 15f) = worker.execute {
    if (embedder == null) return@execute
    enrollment = Enrollment(name, me, source, targetSec)
    _state.update { it.copy(enrolling = EnrollState(name, source, 0f, targetSec)) }
    log("recording a voice from the ${source.wire} mic (${targetSec.toInt()} s of speech)")
  }

  fun cancelEnrollment() = worker.execute {
    enrollment = null
    _state.update { it.copy(enrolling = null) }
  }

  private fun enrollStep(en: Enrollment, audio: FloatArray) {
    en.add(audio)
    _state.update { it.copy(enrolling = EnrollState(en.name, en.source, en.seconds, en.targetSec)) }
    if (!en.done) return
    enrollment = null
    _state.update { it.copy(enrolling = null) }
    val emb = embedder ?: return
    val t0 = clock()
    try {
      val p = en.finish(emb)
      log("voice recorded: ${"%.0f".format(p.seconds)} s of speech in ${(clock() - t0) / 1_000_000} ms")
      onEnrolled(p)
    } catch (e: Exception) {
      log("voice recording failed: $e")
    }
  }

  fun setSpeakerLabels(on: Boolean) = _state.update { it.copy(speakerLabels = on) }

  /** Lens shows only this saved voice (null = everyone). */
  fun setFocus(name: String?) = _state.update { it.copy(focus = name) }

  /** Test helper: wait for noise removal and then the worker. */
  fun drainAll() {
    denoise?.drain()
    drain()
  }

  private fun acceptNow(source: Source, samples: ShortArray, queued: Long) {
    val now = clock()
    backlogNs = now - queued
    lastAudioAt[source] = now
    peakDb[source] = maxOf(peakDb[source] ?: -90, dbfs(samples))
    recordEnergy(source, samples, now)
    countBytes(source, samples.size * 2, now)
    engine.accept(source, samples, listener)
  }

  fun setMode(mode: Mode) = worker.execute {
    val old = _state.value.mode
    if (mode == old) return@execute
    engine.flush(null, listener)
    if (sttLanguage(mode) != sttLanguage(old)) engine.configure(sttLanguage(mode))
    _state.update { it.copy(mode = mode) }
    outputs(status())
  }

  fun flush() = worker.execute { engine.flush(null, listener) }

  /**
   * Swap the engine (e.g. stub -> Parakeet). [make] runs on the worker thread because loading models takes seconds and
   * must not race with audio. The old engine is released FIRST so two large models are never in RAM together; if
   * loading fails we fall back to the stub and [onError] gets the cause.
   */
  fun setEngine(make: () -> Engine, onError: (Throwable) -> Unit = {}) = worker.execute {
    _state.update { it.copy(engine = "loading…") }
    engine.flush(null, listener)
    engine.close()
    epoch++
    openKeys.clear()
    val lang = sttLanguage(_state.value.mode)
    engine = try {
      make().also { it.configure(lang) }
    } catch (t: Throwable) {
      onError(t)
      StubEngine().also { it.configure(lang) }
    }
    _state.update { it.copy(engine = engine.name, partials = emptyMap()) }
    outputs(status())
  }

  /** Same idea for translation models. */
  fun setTranslators(make: () -> Translators, onError: (Throwable) -> Unit = {}) = worker.execute {
    translators.close()
    translators = try {
      make()
    } catch (t: Throwable) {
      onError(t)
      NoTranslation
    }
    _state.update { it.copy(translator = translators.name) }
    outputs(status())
  }

  fun sourceStopped(source: Source) = worker.execute {
    engine.flush(source, listener)
    lastAudioAt.remove(source)
    // 12-30 log: "backlog 496 ms" stayed in the status line for 40 min after the glasses left
    if (lastAudioAt.isEmpty()) backlogNs = 0
    _state.update { it.copy(liveSources = it.liveSources - source, inputBytesPerSec = it.inputBytesPerSec - source) }
    outputs(status())
  }

  fun setClients(n: Int) = _state.update { it.copy(clients = n, glassesMic = if (n == 0) null else it.glassesMic) }

  fun setGlassesMic(state: String) = _state.update { it.copy(glassesMic = state) }

  /** Phone heat (Android thermal status). Crossing [HOT_THERMAL] tells the clients (lens marker). */
  fun setThermal(level: Int) {
    val wasHot = isHot()
    _state.update { it.copy(thermal = level) }
    if (isHot() != wasHot) {
      log(if (isHot()) "phone hot (thermal $level): fewer live updates" else "phone cooled down (thermal $level)")
      outputs(status())
    }
  }

  fun setLensOriginal(on: Boolean) {
    _state.update { it.copy(lensOriginal = on) }
    outputs(status())
  }


  fun status(): StatusMessage = _state.value.let {
    val m = it.mode
    StatusMessage(
      direction = if (m is Mode.Single) m.direction.wire else "conversation",
      engine = it.engine,
      source = it.liveSources.joinToString(",") { s -> s.wire }.ifEmpty { null },
      clients = it.clients,
      mode = if (m is Mode.Conversation) "conversation" else "single",
      mine = (m as? Mode.Conversation)?.mine?.wire,
      theirs = (m as? Mode.Conversation)?.theirs?.wire,
      translator = it.translator,
      lensOriginal = it.lensOriginal,
      thermal = it.thermal,
    )
  }

  fun close() {
    denoise?.close()
    worker.execute {
      engine.close()
      translators.close()
      embedder?.close()
    }
    worker.shutdown()
    worker.awaitTermination(2, TimeUnit.SECONDS)
  }

  /** Test helper: wait until everything queued so far has run. */
  fun drain() = worker.submit {}.get(10, TimeUnit.SECONDS)

  private fun countBytes(source: Source, n: Int, now: Long) {
    byteCounters[source] = (byteCounters[source] ?: 0) + n
    val elapsed = now - counterWindowStart
    val live = lastAudioAt.filterValues { now - it < LIVE_MS * 1_000_000 }.keys
    if (live != _state.value.liveSources) {
      _state.update { it.copy(liveSources = live) }
      outputs(status())
    }
    if (elapsed >= 1_000_000_000L) {
      val rates = byteCounters.mapValues { (it.value * 1_000_000_000L / elapsed).toInt() }
      byteCounters.clear()
      counterWindowStart = now
      val levels = live.associateWith { peakDb[it] ?: -90 }
      peakDb.clear()
      _state.update { it.copy(inputBytesPerSec = rates, levelsDb = levels) }
    }
  }

  companion object {
    /** A mic counts as live if it sent audio within this window. */
    const val LIVE_MS = 3000L
    /** how much per-chunk loudness history to keep for the speaker decision */
    const val HISTORY_MS = 30_000L
    /** another mic may take over an audience's interim after this long without updates from the owner */
    const val INTERIM_OWNER_NS = 6_000_000_000L
    /** an interim this long without a sentence end is translated anyway (run-on speakers) */
    const val RUN_ON_CHARS = 60
    /** words an interim needs before its language (= screen) is decided */
    const val MIN_ROUTE_WORDS = 4
    /** with no clear language, the mic's home language decides once the interim has this many words */
    const val FALLBACK_ROUTE_WORDS = 8
    /** an interim needs this many words to count as evidence against its route */
    const val SWITCH_WORDS = 6
    /** this many such interims in a row move the live text to the other screen */
    const val SWITCH_CONFIRM = 2
    /** a run-on interim is translated again only after growing this much */
    const val RUN_ON_STEP_CHARS = 40
    /** PowerManager.THERMAL_STATUS_MODERATE */
    const val HOT_THERMAL = 2
    /** no speech for this long: a new conversation, session speaker letters start again */
    const val SESSION_GAP_NS = 15 * 60_000_000_000L
  }
}

/** RMS level of a chunk in dBFS (-90 for digital silence). */
fun dbfs(samples: ShortArray): Int {
  if (samples.isEmpty()) return -90
  var sum = 0.0
  for (s in samples) sum += s.toDouble() * s
  val rms = Math.sqrt(sum / samples.size) / 32768.0
  return if (rms <= 0.0) -90 else maxOf(-90, (20 * Math.log10(rms)).toInt())
}

/** PCM s16le bytes -> samples. Odd trailing byte is dropped. */
fun pcm16leToShorts(bytes: ByteArray, offset: Int = 0, length: Int = bytes.size): ShortArray {
  val out = ShortArray(length / 2)
  for (i in out.indices) {
    val lo = bytes[offset + 2 * i].toInt() and 0xFF
    val hi = bytes[offset + 2 * i + 1].toInt()
    out[i] = ((hi shl 8) or lo).toShort()
  }
  return out
}
