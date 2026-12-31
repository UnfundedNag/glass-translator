package com.nickjohnson.g2translator.engine

import com.nickjohnson.g2translator.core.RemoteStt

import android.os.Debug
import com.k2fsa.sherpa.onnx.FeatureConfig
import com.k2fsa.sherpa.onnx.OfflineModelConfig
import com.k2fsa.sherpa.onnx.OfflineRecognizer
import com.k2fsa.sherpa.onnx.OfflineRecognizerConfig
import com.k2fsa.sherpa.onnx.OfflineTransducerModelConfig
import com.k2fsa.sherpa.onnx.OfflineWhisperModelConfig
import com.k2fsa.sherpa.onnx.SileroVadModelConfig
import com.k2fsa.sherpa.onnx.Vad
import com.k2fsa.sherpa.onnx.VadModelConfig
import com.nickjohnson.g2translator.core.Engine
import com.nickjohnson.g2translator.core.EngineListener
import com.nickjohnson.g2translator.core.ModelCatalog
import com.nickjohnson.g2translator.core.ModelKind
import com.nickjohnson.g2translator.core.ModelSpec
import com.nickjohnson.g2translator.core.ModelStore
import com.nickjohnson.g2translator.core.SAMPLE_RATE
import com.nickjohnson.g2translator.core.Segmenter
import com.nickjohnson.g2translator.core.Source

/**
 * Silero VAD per audio source (speech vs non-speech; maxSpeechDuration caps runaway utterances) + ONE shared offline
 * sherpa-onnx recognizer. Per-source VADs let both mics run at once in conversation mode without mixing utterances;
 * sharing the recognizer avoids loading a ~700 MB model twice. Models load from downloaded files (AssetManager = null).
 */
class SherpaEngine(
  private val store: ModelStore,
  private val stt: ModelSpec,
  private val threads: Int = 4,
  private val minSilenceSec: Float = 0.4f,
  /** Silero speech probability threshold; lower catches more speech in noise (car), and more noise */
  private val vadThreshold: Float = 0.5f,
  /** Silero's own cap (it then forces a split with a high threshold); our own cut at [Segmenter.MAX_SEC] comes first */
  private val maxSpeechSec: Float = 30f,
  /** re-decode the utterance so far every this many seconds while someone talks; 0 = off */
  private val interimEverySec: Float = if (stt.kind == ModelKind.STT_TRANSDUCER) 2f else 0f,
  /** lab speech server (0.6.0): tried first for each decode when it is expected to answer about as fast */
  private val remote: RemoteStt? = null,
  private val log: (String) -> Unit = {},
) : Engine {
  override val name = "sherpa ${stt.id}"

  private val window = 512 // Silero needs 512-sample windows at 16 kHz

  private inner class SourceVad(val source: Source) {
    val vad = Vad(
      null,
      VadModelConfig(
        sileroVadModelConfig = SileroVadModelConfig(
          model = store.path(ModelCatalog.sileroVad, "silero_vad.onnx"),
          threshold = vadThreshold,
          minSilenceDuration = minSilenceSec,
          minSpeechDuration = 0.25f,
          windowSize = window,
          maxSpeechDuration = maxSpeechSec,
        ),
        sampleRate = SAMPLE_RATE,
        numThreads = 1,
        provider = "cpu",
      ),
    )
    val pending = FloatArray(window)
    var pendingLen = 0
    var id = 0L
    var speechSamples = 0L
    var lastPartialAt = 0L
    var wasSpeech = false
    // streaming: audio of the current utterance (+ pre-roll, since the VAD reacts a little late)
    val preRoll = ArrayDeque<Pair<FloatArray, Double>>()
    var speechBuf = FloatArray(SAMPLE_RATE * 4)
    var speechLen = 0
    /** loudness of each window in [speechBuf] (always whole windows), to find a breath to cut at */
    val bufDb = ArrayList<Double>()
    var lastInterimAt = 0
    var interimsSkipped = 0
    var cuts = 0
    var backlogMs = 0L
    /** this utterance is the remainder of a cut one (same speaker, still talking) */
    var continued = false
    // missed-speech evidence: per 10 s, how much was LOUD (well above this mic's noise floor) vs called SPEECH
    val windowDb = ArrayList<Double>()
    var speechWindows = 0

    fun append(w: FloatArray, db: Double) {
      if (speechLen + w.size > speechBuf.size) speechBuf = speechBuf.copyOf(maxOf(speechBuf.size * 2, speechLen + w.size))
      System.arraycopy(w, 0, speechBuf, speechLen, w.size)
      speechLen += w.size
      bufDb += db
    }

    fun clearBuf() { speechLen = 0; bufDb.clear(); lastInterimAt = 0 }
  }

  private val vads = HashMap<Source, SourceVad>()
  private var recognizer: OfflineRecognizer? = null
  private var recognizerLang: String? = "unset"

  var lastLoadMs = 0L
    private set

  override fun configure(language: String?) {
    val t0 = System.nanoTime()
    vads.values.forEach { it.vad.reset(); it.pendingLen = 0; it.wasSpeech = false }
    // Whisper: fixed language, or "" = detect (conversation mode). Parakeet always detects, so never reloads.
    val lang = if (stt.kind == ModelKind.STT_WHISPER) language ?: "" else "auto"
    if (recognizer == null || recognizerLang != lang) {
      recognizer?.release()
      recognizer = OfflineRecognizer(null, recognizerConfig(lang))
      recognizerLang = lang
    }
    lastLoadMs = (System.nanoTime() - t0) / 1_000_000
    log("$name ready, language=${lang.ifEmpty { "detect" }} (load ${lastLoadMs} ms, pss ${Debug.getPss() / 1024} MB)")
  }

  private fun recognizerConfig(lang: String): OfflineRecognizerConfig {
    fun p(n: String) = store.path(stt, n)
    val model = when (stt.kind) {
      ModelKind.STT_WHISPER -> {
        val prefix = stt.files.first().name.substringBefore('-') // "small" / "turbo"
        OfflineModelConfig(
          whisper = OfflineWhisperModelConfig(
            encoder = p("$prefix-encoder.int8.onnx"),
            decoder = p("$prefix-decoder.int8.onnx"),
            language = lang,
            task = "transcribe",
          ),
          tokens = p("$prefix-tokens.txt"),
          numThreads = threads,
          provider = "cpu",
        )
      }
      ModelKind.STT_TRANSDUCER -> OfflineModelConfig(
        transducer = OfflineTransducerModelConfig(
          encoder = p("encoder.int8.onnx"),
          decoder = p("decoder.int8.onnx"),
          joiner = p("joiner.int8.onnx"),
        ),
        tokens = p("tokens.txt"),
        modelType = "nemo_transducer",
        numThreads = threads,
        provider = "cpu",
      )
      else -> error("${stt.id} is not a speech-to-text model")
    }
    return OfflineRecognizerConfig(
      featConfig = FeatureConfig(sampleRate = SAMPLE_RATE, featureDim = 80),
      modelConfig = model,
      decodingMethod = "greedy_search",
    )
  }

  override fun accept(source: Source, samples: ShortArray, listener: EngineListener) {
    val s = vads.getOrPut(source) { SourceVad(source) }
    val f = FloatArray(samples.size) { samples[it] / 32768f }
    var i = 0
    while (i < f.size) {
      val n = minOf(window - s.pendingLen, f.size - i)
      System.arraycopy(f, i, s.pending, s.pendingLen, n)
      s.pendingLen += n
      i += n
      if (s.pendingLen == window) {
        val w = s.pending.copyOf()
        s.vad.acceptWaveform(w)
        s.pendingLen = 0
        val speech = s.vad.isSpeechDetected()
        val db = windowDb(w)
        s.backlogMs = listener.backlogMs()
        if (speech) {
          if (!s.wasSpeech) {
            s.id++
            s.continued = false
            s.speechSamples = 0
            s.lastPartialAt = 0
            s.clearBuf()
            s.preRoll.forEach { s.append(it.first, it.second) }
          }
          s.speechSamples += window
          s.append(w, db)
          if (s.speechSamples - s.lastPartialAt >= SAMPLE_RATE / 2) {
            s.lastPartialAt = s.speechSamples
            listener.onPartial(source, s.id, "… listening ${"%.1f".format(s.speechSamples.toFloat() / SAMPLE_RATE)} s")
          }
          if (s.speechLen >= Segmenter.MAX_SEC * SAMPLE_RATE) {
            cut(s, listener)
          } else if (interimEverySec > 0 && s.speechLen - s.lastInterimAt >= interimEvery(listener) * SAMPLE_RATE) {
            s.lastInterimAt = s.speechLen
            // behind real time (slow phone in a pocket, long decode): skip this optional update so we catch up
            if (s.backlogMs > MAX_BACKLOG_MS) s.interimsSkipped++ else interim(s, listener)
          }
        }
        s.preRoll.addLast(w to db)
        while (s.preRoll.size > PRE_ROLL_WINDOWS) s.preRoll.removeFirst()
        s.wasSpeech = speech
        s.windowDb += db
        if (speech) s.speechWindows++
        if (s.windowDb.size >= STATS_WINDOWS) logStats(s)
        drain(s, listener, eosNs = System.nanoTime() - (minSilenceSec * 1e9).toLong())
      }
    }
  }

  override fun flush(source: Source?, listener: EngineListener) {
    for (s in vads.values) {
      if (source != null && s.source != source) continue
      s.vad.flush()
      drain(s, listener, eosNs = System.nanoTime())
      s.wasSpeech = false
    }
  }

  /** hot phone: interim re-decodes every 3 s instead of 2 (less work, a little less live) */
  private fun interimEvery(listener: EngineListener) = if (listener.hot()) interimEverySec * HOT_INTERIM_FACTOR else interimEverySec

  private fun windowDb(w: FloatArray): Double {
    var sum = 0.0
    for (x in w) sum += x * x
    return 10 * Math.log10(maxOf(sum / w.size, 1e-9))
  }

  /**
   * One line per mic per ~10 s: "loud" = windows > noise floor (10th percentile) + 12 dB. Lots of loud time but
   * little speech = the VAD is probably rejecting speech in noise (Nick: "it might not always pick up" in the car).
   */
  private fun logStats(s: SourceVad) {
    val sorted = s.windowDb.sorted()
    val floor = sorted[sorted.size / 10]
    val loud = s.windowDb.count { it > floor + 12 }
    val n = s.windowDb.size
    val loudPct = loud * 100 / n
    val speechPct = s.speechWindows * 100 / n
    val flag = if (loudPct - speechPct >= 25) "  <- POSSIBLY MISSED SPEECH" else ""
    log("vad ${s.source.wire}: loud $loudPct% speech $speechPct% (floor ${floor.toInt()} dB, thr $vadThreshold), " +
      "cuts ${s.cuts}, interims skipped ${s.interimsSkipped}, backlog ${s.backlogMs} ms" + flag)
    s.windowDb.clear()
    s.speechWindows = 0
    s.cuts = 0
    s.interimsSkipped = 0
  }

  /** Decode the utterance so far (Parakeet: ~0.4 s for 10 s of audio) and report it as an interim transcript. */
  private fun interim(s: SourceVad, listener: EngineListener) {
    val audio = s.speechBuf.copyOf(s.speechLen)
    val (text, where) = transcribe(audio) ?: return
    log("interim ${s.source.wire}#${s.id} ${s.speechLen * 1000L / SAMPLE_RATE} ms audio -> ${text.length} chars, $where")
    if (text.isNotEmpty()) listener.onPartialTranscript(s.source, s.id, text, s.continued, audio)
  }

  /** Lab first when [remote] expects it to answer about as fast, else (or on any lab failure) the phone. */
  private fun transcribe(samples: FloatArray): Pair<String, String>? {
    val audioMs = samples.size * 1000L / SAMPLE_RATE
    remote?.transcribe(samples, audioMs)?.let { return it.text to "lab ${it.totalMs} ms (server ${it.serverMs})" }
    val rec = recognizer ?: return null
    val stream = rec.createStream()
    try {
      stream.acceptWaveform(samples, SAMPLE_RATE)
      val t0 = System.nanoTime()
      rec.decode(stream)
      val text = rec.getResult(stream).text.trim()
      val ms = (System.nanoTime() - t0) / 1_000_000
      remote?.phoneDone(audioMs, ms)
      return text to "phone $ms ms"
    } finally {
      stream.release()
    }
  }

  /**
   * Utterance reached [Segmenter.MAX_SEC]: finalize it up to the quietest moment of its last few seconds and carry the
   * rest over as the next utterance (same speaker, still talking).
   */
  private fun cut(s: SourceVad, listener: EngineListener) {
    val n = s.bufDb.size
    val from = maxOf(1, n - (Segmenter.SEARCH_SEC * SAMPLE_RATE / window).toInt())
    val at = Segmenter.quietestCut(s.bufDb, from, n)
    val head = s.speechBuf.copyOf(at * window)
    val tail = s.speechBuf.copyOfRange(at * window, s.speechLen)
    val tailDb = s.bufDb.subList(at, n).toList()
    log("cut ${s.source.wire}#${s.id} at ${at * window * 1000L / SAMPLE_RATE} ms (${"%.0f".format(s.bufDb[at])} dB), still talking")
    s.cuts++
    decodeFinal(s, head, listener, eosNs = System.nanoTime())
    s.id++
    s.continued = true
    s.clearBuf()
    s.speechSamples = tail.size.toLong()
    s.lastPartialAt = 0
    for (k in tailDb.indices) s.append(tail.copyOfRange(k * window, (k + 1) * window), tailDb[k])
  }

  /**
   * The VAD closed a segment (a real pause): finalize OUR buffer of this utterance. The VAD's own copy is dropped,
   * because after a [cut] it would contain audio that was already transcribed.
   */
  private fun drain(s: SourceVad, listener: EngineListener, eosNs: Long) {
    var ended = false
    while (!s.vad.empty()) { s.vad.pop(); ended = true }
    if (ended && s.speechLen > 0) {
      decodeFinal(s, s.speechBuf.copyOf(s.speechLen), listener, eosNs)
      s.clearBuf()
    }
  }

  private fun decodeFinal(s: SourceVad, samples: FloatArray, listener: EngineListener, eosNs: Long) {
    val audioMs = samples.size * 1000L / SAMPLE_RATE
    // logged BEFORE decoding: if the app dies inside native code, this is the last line in the saved log
    log("decode start ${s.source.wire}#${s.id} ${stt.id} audio ${audioMs} ms, pss ${Debug.getPss() / 1024} MB")
    val (text, where) = transcribe(samples) ?: return
    val textNs = System.nanoTime()
    log("decode done  ${s.source.wire}#${s.id} $where, ${text.length} chars")
    if (text.isNotEmpty()) listener.onTranscript(s.source, s.id, text, eosNs, textNs, audioMs, samples)
  }

  companion object {
    /** ~0.5 s of audio kept before the VAD says "speech", so interim decodes don't miss the first syllable */
    private const val PRE_ROLL_WINDOWS = 16
    /** 312 windows x 32 ms = ~10 s */
    private const val STATS_WINDOWS = 312
    /** skip interim decodes while the pipeline is more than this far behind real time */
    private const val MAX_BACKLOG_MS = 1000L
    /** interim interval multiplier while the phone is hot */
    private const val HOT_INTERIM_FACTOR = 1.5f
  }

  override fun close() {
    vads.values.forEach { it.vad.release() }
    vads.clear()
    recognizer?.release()
    recognizer = null
  }
}
