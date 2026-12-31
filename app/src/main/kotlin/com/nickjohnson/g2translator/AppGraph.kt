package com.nickjohnson.g2translator

import android.content.Context
import android.content.SharedPreferences
import android.util.Log
import com.nickjohnson.g2translator.core.Denoiser
import com.nickjohnson.g2translator.core.Direction
import com.nickjohnson.g2translator.core.GtcrnDenoiser
import com.nickjohnson.g2translator.core.Mode
import com.nickjohnson.g2translator.core.ModelCatalog
import com.nickjohnson.g2translator.core.ModelKind
import com.nickjohnson.g2translator.core.MtSet
import com.nickjohnson.g2translator.core.ModelSpec
import com.nickjohnson.g2translator.core.ModelStore
import com.nickjohnson.g2translator.core.Pipeline
import com.nickjohnson.g2translator.core.Source
import com.nickjohnson.g2translator.core.StubEngine
import com.nickjohnson.g2translator.core.VoiceProfile
import com.nickjohnson.g2translator.core.mt.LangId.Lang
import com.nickjohnson.g2translator.core.mt.OpusMt
import com.nickjohnson.g2translator.engine.SherpaDenoiser
import com.nickjohnson.g2translator.engine.SherpaEngine
import com.nickjohnson.g2translator.engine.SherpaVoice
import java.io.File
import java.time.LocalTime
import java.time.format.DateTimeFormatter
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.serialization.Serializable
import kotlinx.serialization.json.Json

sealed interface ModelStatus {
  data object Missing : ModelStatus
  data class Downloading(val done: Long, val total: Long) : ModelStatus
  data object Ready : ModelStatus
  data class Failed(val message: String) : ModelStatus
}

/** On-disk form of a saved voice (app-private voices.json; never backed up, never in logs or the report). */
@Serializable
private data class StoredVoice(val name: String, val me: Boolean, val seconds: Float, val vector: List<Float>)

/** Process-wide singletons shared by the service and the UI (same process). */
object AppGraph {
  val pipeline: Pipeline by lazy { Pipeline(StubEngine(), savedMode(), log = ::log) }

  val serviceRunning = MutableStateFlow(false)
  val phoneMicOn = MutableStateFlow(false)
  val logLines = MutableStateFlow<List<String>>(emptyList())
  val modelStatus = MutableStateFlow<Map<String, ModelStatus>>(emptyMap())
  /** id of the STT model in use, or null for the stub */
  val activeStt = MutableStateFlow<String?>(null)

  private val scope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
  private lateinit var appCtx: Context
  fun context(): Context = appCtx
  private lateinit var store: ModelStore

  /** id of the live noise-removal model, or null = off (0.4.5) */
  val denoise = MutableStateFlow<String?>(null)
  /** phone mic through Android's voice-call path (Pixel's own multi-mic noise suppression) instead of raw speech */
  val micVoiceCall = MutableStateFlow(false)
  val recorder = SampleRecorder()
  /** saved voices (0.4.7 "who is talking") */
  val voices = MutableStateFlow<List<VoiceProfile>>(emptyList())
  /** voice model on? (needs the download) */
  val voiceOn = MutableStateFlow(false)
  /** translation choice (0.4.8): MtSet id the user picked, and the set actually loaded */
  val mtChoice = MutableStateFlow(ModelCatalog.better.id)
  val mtLoaded = MutableStateFlow<String?>(null)
  /** translator threads (0.4.8; was a fixed 4, which was no faster than 1 on the dev box: compare "mt ... ms" log lines) */
  val mtThreads = MutableStateFlow(2)
  /**
   * Live text (0.5.1): re-decode and re-translate the sentence while someone is still talking. Off by default: the
   * logs showed about two thirds of the speech and translation work went into these half sentences, and they were
   * hard to read anyway. Off = one decode and one translation per utterance (the lens shows "listening" meanwhile).
   */
  val liveText = MutableStateFlow(false)
  /** live text update interval: 2 s (most live) or 4 s (about half the interim work) (0.5.2) */
  val liveTextEvery = MutableStateFlow(2f)
  /** skip noise removal while it's quiet (0.5.2): see [DenoiseStage] quiet gate */
  val quietGate = MutableStateFlow(true)
  /** lab speech server (0.6.0): base URL, bearer token, and when to use it: "off", "wifi" (default) or "always" */
  val labUrl = MutableStateFlow("")
  val labToken = MutableStateFlow("")
  val labMode = MutableStateFlow("wifi")
  private lateinit var prefs: SharedPreferences
  @Volatile private var cancelDownload = false

  private val fmt = DateTimeFormatter.ofPattern("HH:mm:ss")

  fun init(ctx: Context) {
    if (::store.isInitialized) return
    Diagnostics.init(ctx)
    Diagnostics.lastExitsSummary().lines().filter { it.isNotBlank() && !it.startsWith(" ") }.take(3)
      .forEach { log("previous exit: ${it.trim().take(160)}") }
    appCtx = ctx.applicationContext
    prefs = ctx.getSharedPreferences("settings", Context.MODE_PRIVATE)
    vadThreshold.value = prefs.getFloat("vadThreshold", 0.5f)
    denoise.value = prefs.getString("denoise", null)
    micVoiceCall.value = prefs.getBoolean("micVoiceCall", false)
    // 0.4.6 restaurant log: noise removal was already on from 0.4.5, so the "back to 0.5" in setDenoise never ran and
    // the detector stayed at 0.3 (speech 100%, sentences chopped every 5-8 s, stray words in silence)
    if (denoise.value != null && vadThreshold.value < 0.5f) {
      log("voice detector ${vadThreshold.value} -> 0.5 (noise removal is on; lower calls cleaned noise speech)")
      vadThreshold.value = 0.5f
      prefs.edit().putFloat("vadThreshold", 0.5f).apply()
    }
    pipeline.tap = { source, samples, now ->
      recorder.feed(source, samples, now)?.let { rec ->
        scope.launch {
          try {
            val files = recorder.save(appCtx, rec)
            log("recording saved to Download/G2Translator: ${files.joinToString().ifEmpty { "(no mic delivered audio)" }} [${recorder.settings()}]")
            recorder.status.value = if (files.isEmpty()) "no mic delivered audio" else "saved to Download/G2Translator: ${files.joinToString()}"
          } catch (e: Exception) {
            log("recording save failed: $e")
            recorder.status.value = "save failed: ${e.message}"
          }
        }
      }
    }
    // internal storage: not backed up (allowBackup=false), not visible to other apps
    store = ModelStore(File(ctx.filesDir, "models"))
    refreshModels()
    // restore last choices so the phone is ready without re-tapping after every restart
    liveText.value = prefs.getBoolean("liveText", false)
    liveTextEvery.value = prefs.getFloat("liveTextEvery", 2f)
    quietGate.value = prefs.getBoolean("quietGate", true)
    labUrl.value = prefs.getString("labUrl", DEFAULT_LAB_URL) ?: ""
    labToken.value = prefs.getString("labToken", "") ?: ""
    labMode.value = prefs.getString("labMode", "wifi") ?: "wifi"
    // the user's last choice, else Parakeet (the step 2 winner: ~10x faster than Whisper, handles Nick's Portuguese)
    (prefs.getString("stt", null)?.let(ModelCatalog::byId)?.takeIf { store.isInstalled(it) }
      ?: ModelCatalog.parakeetV3.takeIf { store.isInstalled(it) })?.let(::useStt)
    mtChoice.value = ModelCatalog.mtSet(prefs.getString("mtSet", null))?.id ?: ModelCatalog.better.id
    mtThreads.value = prefs.getInt("mtThreads", 2)
    installedMtSet()?.let(::useTranslation)
    applyDenoise()
    pipeline.setLensOriginal(prefs.getBoolean("lensOriginal", false))
    voices.value = loadVoices()
    pipeline.setVoices(voices.value)
    pipeline.onEnrolled = { p -> saveVoices(voices.value.filterNot { it.name == p.name } + p) }
    pipeline.setSpeakerLabels(prefs.getBoolean("speakerLabels", true))
    pipeline.setFocus(prefs.getString("focus", null)?.takeIf { f -> voices.value.any { it.name == f } })
    voiceOn.value = prefs.getBoolean("voiceOn", false)
    applyVoice()
  }

  // ---- who is talking (0.4.7) -------------------------------------------------------------------------------------

  private val voiceFile get() = File(appCtx.filesDir, "voices.json")
  private val json = Json { ignoreUnknownKeys = true }

  private fun loadVoices(): List<VoiceProfile> = try {
    if (!voiceFile.exists()) emptyList()
    else json.decodeFromString<List<StoredVoice>>(voiceFile.readText()).map { VoiceProfile(it.name, it.vector.toFloatArray(), it.me, it.seconds) }
  } catch (e: Exception) {
    log("saved voices unreadable: ${e.javaClass.simpleName}")
    emptyList()
  }

  private fun saveVoices(list: List<VoiceProfile>) {
    // only one "me"
    val fixed = list.lastOrNull { it.me }?.let { me -> list.map { if (it.me && it !== me) it.copy(me = false) else it } } ?: list
    voiceFile.writeText(json.encodeToString(fixed.map { StoredVoice(it.name, it.me, it.seconds, it.vector.toList()) }))
    voices.value = fixed
    pipeline.setVoices(fixed)
    log("saved voices: ${fixed.size}")
  }

  fun deleteVoice(name: String) {
    saveVoices(voices.value.filterNot { it.name == name })
    if (prefs.getString("focus", null) == name) setFocus(null)
  }

  /** Voice model on/off (downloads it first if needed). */
  fun setVoiceOn(on: Boolean) {
    if (on && !store.isInstalled(ModelCatalog.voice)) {
      download(listOf(ModelCatalog.voice)) { setVoiceOn(true) }
      return
    }
    voiceOn.value = on
    prefs.edit().putBoolean("voiceOn", on).apply()
    log("who is talking -> ${if (on) "on" else "off"}")
    applyVoice()
  }

  private fun applyVoice() {
    val spec = ModelCatalog.voice.takeIf { voiceOn.value && store.isInstalled(it) }
    pipeline.setVoiceModel(spec?.id, spec?.let { s -> { SherpaVoice(store, s) } })
  }

  fun startVoiceRecording(name: String, me: Boolean, source: Source) = pipeline.startEnrollment(name.trim(), me, source)

  fun cancelVoiceRecording() = pipeline.cancelEnrollment()

  fun setSpeakerLabels(on: Boolean) {
    pipeline.setSpeakerLabels(on)
    prefs.edit().putBoolean("speakerLabels", on).apply()
  }

  fun setFocus(name: String?) {
    pipeline.setFocus(name)
    prefs.edit().putString("focus", name).apply()
    log(if (name == null) "lens shows everyone" else "lens shows one saved voice only")
  }

  fun log(msg: String) {
    Log.i("G2Translator", msg)
    val line = "${LocalTime.now().format(fmt)} $msg"
    Diagnostics.appendLog(line)
    logLines.update { (it + line).takeLast(40) }
  }

  // ---- mode -------------------------------------------------------------------------------------------------------

  private fun savedMode(): Mode {
    if (!::prefs.isInitialized) return Mode.Single(Direction.EN_PT)
    return when (prefs.getString("mode", "single")) {
      "conversation" -> Mode.Conversation(
        mine = Lang.valueOf(prefs.getString("mine", "EN")!!),
        theirs = Lang.valueOf(prefs.getString("theirs", "PT")!!),
      )
      else -> Mode.Single(Direction.fromWire(prefs.getString("direction", "en-pt")!!) ?: Direction.EN_PT)
    }
  }

  val vadThreshold = MutableStateFlow(0.5f)

  /** Live text on/off; reloads the current speech model (~3 s) so it takes effect. */
  fun setLiveText(on: Boolean) {
    liveText.value = on
    prefs.edit().putBoolean("liveText", on).apply()
    log("live text -> ${if (on) "on" else "off"}")
    activeStt.value?.let(ModelCatalog::byId)?.let(::useStt)
  }

  /** Live text every 2 or 4 s; reloads the current speech model (~3 s) so it takes effect. */
  fun setLiveTextEvery(sec: Float) {
    liveTextEvery.value = sec
    prefs.edit().putFloat("liveTextEvery", sec).apply()
    log("live text interval -> ${sec.toInt()} s")
    activeStt.value?.let(ModelCatalog::byId)?.let(::useStt)
  }

  /** Lab speech server settings; take effect on the next utterance (no reload). */
  fun setLab(url: String, token: String, mode: String) {
    labUrl.value = url.trim()
    labToken.value = token.trim()
    labMode.value = mode
    prefs.edit().putString("labUrl", labUrl.value).putString("labToken", labToken.value).putString("labMode", mode).apply()
    log("lab speech server -> ${if (mode == "off" || labUrl.value.isEmpty()) "off" else "${labUrl.value} ($mode)"}")
  }

  /** Skip noise removal in quiet stretches (battery) on/off; takes effect at once. */
  fun setQuietGate(on: Boolean) {
    quietGate.value = on
    prefs.edit().putBoolean("quietGate", on).apply()
    log("skip noise removal when quiet -> ${if (on) "on" else "off"}")
    applyDenoise()
  }

  /** Voice-detector sensitivity; reloads the current speech model (~3 s) so it takes effect. */
  fun setVadThreshold(t: Float) {
    vadThreshold.value = t
    prefs.edit().putFloat("vadThreshold", t).apply()
    log("voice detector threshold -> $t")
    activeStt.value?.let(ModelCatalog::byId)?.let(::useStt)
  }

  /**
   * Noise removal on (a model from [ModelCatalog.denoise]) or off. Takes effect at once (no model reload): each mic
   * gets its own denoiser thread. Turning it on also puts the voice detector back to 0.5: on cleaned audio 0.3 called
   * everything speech (0.4.5 restaurant log: speech 100%, many empty decodes).
   */
  fun setDenoise(spec: ModelSpec?) {
    denoise.value = spec?.id
    prefs.edit().putString("denoise", spec?.id).apply()
    log("noise removal -> ${spec?.id ?: "off"}")
    applyDenoise()
    if (spec != null && vadThreshold.value != 0.5f) {
      log("voice detector back to 0.5 for cleaned audio")
      setVadThreshold(0.5f)
    }
  }

  private fun applyDenoise() {
    val spec = denoise.value?.let(ModelCatalog::byId)?.takeIf { store.isInstalled(it) }
    pipeline.quietGate = quietGate.value
    pipeline.setDenoiser(
      spec?.id, make = spec?.let { s -> { makeDenoiser(s) } },
      fallback = if (spec == null || spec.id == ModelCatalog.gtcrn.id) null else ({ makeDenoiser(ModelCatalog.gtcrn) }),
    )
  }

  /**
   * GTCRN: our 16-frames-per-call export bundled in the APK (0.5.1, about a quarter of sherpa's per-frame CPU, same
   * output). sherpa's per-frame GTCRN stays as the fallback; DPDFNet2 is sherpa's.
   */
  private fun makeDenoiser(spec: ModelSpec): Denoiser {
    if (spec.id == ModelCatalog.gtcrn.id) {
      try {
        return GtcrnDenoiser(appCtx.assets.open("gtcrn_t16.onnx").use { it.readBytes() })
      } catch (t: Throwable) {
        log("chunked GTCRN failed to start, using sherpa's: $t")
      }
    }
    return SherpaDenoiser(store, spec)
  }

  /** Phone mic path: voice call (Android noise suppression) or plain speech recognition; restarts the phone mic. */
  fun setMicVoiceCall(on: Boolean) {
    micVoiceCall.value = on
    prefs.edit().putBoolean("micVoiceCall", on).apply()
    log("phone mic mode -> ${if (on) "voice call (Android noise suppression)" else "speech (raw)"}")
    if (phoneMicOn.value) TranslatorService.send(appCtx, TranslatorService.ACTION_MIC_RESTART)
  }

  fun startRecording() {
    val st = pipeline.state.value
    val settings = "noise removal ${denoise.value ?: "off"}, phone mic ${if (micVoiceCall.value) "voice call" else "speech"}" +
      ", mode ${if (st.mode is Mode.Conversation) "conversation" else "single"}, live ${st.liveSources.joinToString { it.wire }.ifEmpty { "none" }}"
    recorder.start(settings)
    log("recording a 30 s sample [$settings]")
  }

  fun setLensOriginal(on: Boolean) {
    pipeline.setLensOriginal(on)
    prefs.edit().putBoolean("lensOriginal", on).apply()
  }

  fun setMode(mode: Mode) {
    pipeline.setMode(mode)
    prefs.edit().apply {
      when (mode) {
        is Mode.Single -> putString("mode", "single").putString("direction", mode.direction.wire)
        is Mode.Conversation -> putString("mode", "conversation").putString("mine", mode.mine.name).putString("theirs", mode.theirs.name)
      }
    }.apply()
    log("mode: $mode")
  }

  // ---- models -----------------------------------------------------------------------------------------------------

  fun refreshModels() {
    modelStatus.update { cur ->
      ModelCatalog.all.associate { s ->
        s.id to (cur[s.id]?.takeIf { it is ModelStatus.Downloading } ?: if (store.isInstalled(s)) ModelStatus.Ready else ModelStatus.Missing)
      }
    }
  }

  /** Download [specs] (STT ones also need the VAD). Background; progress in [modelStatus]; [then] runs on success. */
  fun download(specs: List<ModelSpec>, then: () -> Unit = {}) {
    cancelDownload = false
    scope.launch {
      val needVad = specs.any { it.kind.name.startsWith("STT") }
      for (s in listOfNotNull(ModelCatalog.sileroVad.takeIf { needVad }) + specs) {
        if (store.isInstalled(s)) continue
        log("downloading ${s.label} (${s.totalBytes / 1_000_000} MB)")
        try {
          store.install(s, progress = { d, t -> modelStatus.update { it + (s.id to ModelStatus.Downloading(d, t)) } }, cancelled = { cancelDownload })
          modelStatus.update { it + (s.id to ModelStatus.Ready) }
          log("${s.label}: downloaded and verified")
        } catch (e: Exception) {
          modelStatus.update { it + (s.id to ModelStatus.Failed(e.message ?: e.toString())) }
          log("${s.label}: download failed: ${e.message}")
          return@launch
        }
      }
      then()
    }
  }

  fun download(spec: ModelSpec) = download(listOf(spec))

  /** the chosen translation set if downloaded, else any downloaded one (better > fast > original) */
  private fun installedMtSet(): MtSet? =
    (listOfNotNull(ModelCatalog.mtSet(mtChoice.value)) + ModelCatalog.mtSets).firstOrNull { it.specs.all(store::isInstalled) }

  fun downloadTranslation(set: MtSet = ModelCatalog.mtSet(mtChoice.value) ?: ModelCatalog.better) =
    download(set.specs) { useTranslation(set) }

  /** pick a translation set: load it if downloaded, else download it (the current one keeps working meanwhile) */
  fun chooseTranslation(set: MtSet) {
    mtChoice.value = set.id
    prefs.edit().putString("mtSet", set.id).apply()
    if (set.specs.all(store::isInstalled)) useTranslation(set) else downloadTranslation(set)
  }

  fun removeTranslation(set: MtSet) {
    set.specs.forEach(::remove)
    if (mtLoaded.value == set.id) installedMtSet()?.let(::useTranslation)
  }

  fun setMtThreads(n: Int) {
    mtThreads.value = n
    prefs.edit().putInt("mtThreads", n).apply()
    installedMtSet()?.let(::useTranslation)
  }

  fun cancelDownloads() { cancelDownload = true }

  fun remove(spec: ModelSpec) {
    if (activeStt.value == spec.id) useStub()
    store.remove(spec)
    refreshModels()
    log("${spec.label}: deleted")
  }

  fun useStt(spec: ModelSpec) {
    activeStt.value = spec.id
    prefs.edit().putString("stt", spec.id).apply()
    log("loading ${spec.label}…")
    val thr = prefs.getFloat("vadThreshold", 0.5f)
    val interim = if (liveText.value && spec.kind == ModelKind.STT_TRANSDUCER) liveTextEvery.value else 0f
    val remote = if (spec.kind == ModelKind.STT_TRANSDUCER) LabStt else null   // the lab runs Parakeet only
    pipeline.setEngine({ SherpaEngine(store, spec, vadThreshold = thr, interimEverySec = interim, remote = remote, log = ::log) }) { t ->
      log("loading ${spec.label} failed: $t")
      activeStt.value = null
    }
  }

  fun useStub() {
    activeStt.value = null
    prefs.edit().remove("stt").apply()
    pipeline.setEngine({ StubEngine() })
  }

  fun useTranslation(set: MtSet = installedMtSet() ?: ModelCatalog.better) {
    val threads = mtThreads.value
    log("loading translation ${set.engineName} (both directions, $threads threads)…")
    mtLoaded.value = set.id
    pipeline.setTranslators({
      val t0 = System.nanoTime()
      OpusMt(
        store.dir(set.enPt), store.dir(set.ptEn), threads, log = ::log,
        enPtTag = set.enPtTag, ptEnTag = set.ptEnTag, name = set.engineName,
      ).also {
        log("${set.engineName} ready (load ${(System.nanoTime() - t0) / 1_000_000} ms, pss ${android.os.Debug.getPss() / 1024} MB)")
      }
    }) { t ->
      log("loading ${set.engineName} failed: $t")
      mtLoaded.value = null
    }
  }

  /** No default: users enter their own server in Lab speech server. */
  private const val DEFAULT_LAB_URL = ""
}
