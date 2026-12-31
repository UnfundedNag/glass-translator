package com.nickjohnson.g2translator.ui.main

import android.content.ClipData
import android.content.ClipboardManager
import android.content.Intent
import android.os.Debug
import android.widget.Toast
import android.os.Process
import android.os.SystemClock
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.Checkbox
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.FilterChip
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.TopAppBar
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.compose.LocalLifecycleOwner
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import androidx.lifecycle.repeatOnLifecycle
import com.nickjohnson.g2translator.AppGraph
import com.nickjohnson.g2translator.Diagnostics
import com.nickjohnson.g2translator.ModelStatus
import com.nickjohnson.g2translator.core.Audience
import com.nickjohnson.g2translator.core.Interim
import com.nickjohnson.g2translator.core.Direction
import com.nickjohnson.g2translator.core.Mode
import com.nickjohnson.g2translator.core.NoTranslation
import com.nickjohnson.g2translator.core.PipelineState
import com.nickjohnson.g2translator.core.Utterance
import com.nickjohnson.g2translator.core.wire
import com.nickjohnson.g2translator.core.ModelCatalog
import com.nickjohnson.g2translator.core.PORT
import com.nickjohnson.g2translator.core.Source
import kotlinx.coroutines.delay

/** Debug-first screen for the PoC: controls, mode, conversation view, status, models, results with timings, log. */
@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun MainScreen(onStart: () -> Unit, onStop: () -> Unit, onPhoneMic: (Boolean) -> Unit) {
  val st by AppGraph.pipeline.state.collectAsStateWithLifecycle()
  val running by AppGraph.serviceRunning.collectAsStateWithLifecycle()
  val micOn by AppGraph.phoneMicOn.collectAsStateWithLifecycle()
  val log by AppGraph.logLines.collectAsStateWithLifecycle()
  val res = rememberResourceUsage()
  val mode = st.mode

  Scaffold(topBar = { TopAppBar(title = { Text("G2 Translator (PoC)") }) }) { pad ->
    LazyColumn(
      modifier = Modifier.padding(pad).padding(horizontal = 12.dp),
      verticalArrangement = Arrangement.spacedBy(8.dp),
    ) {
      item {
        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
          if (running) OutlinedButton(onClick = onStop) { Text("Stop service") }
          else Button(onClick = onStart) { Text("Start service") }
          Button(enabled = running, onClick = { onPhoneMic(!micOn) }) { Text(if (micOn) "Phone mic off" else "Phone mic on") }
        }
      }
      item { WarningsBanner(st) }
      if (st.thermal >= 2) item { HeatBanner(st.thermal) }
      item { MicsCard(st, micOn, running) }
      item { NoiseCard(running) }
      item { VoicesCard(st, running) }
      item {
        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
          FilterChip(selected = mode is Mode.Single, onClick = { AppGraph.setMode(Mode.Single(Direction.EN_PT)) }, label = { Text("Single") })
          FilterChip(selected = mode is Mode.Conversation, onClick = { AppGraph.setMode(Mode.Conversation()) }, label = { Text("Conversation") })
          OutlinedButton(onClick = { AppGraph.pipeline.flush() }) { Text("End utterance") }
        }
      }
      item {
        when (mode) {
          is Mode.Single -> Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            Direction.entries.forEach { d ->
              FilterChip(selected = mode.direction == d, onClick = { AppGraph.setMode(Mode.Single(d)) }, label = { Text("${d.from} → ${d.to}") })
            }
          }
          is Mode.Conversation -> Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            Text(
              "Glasses show: ${mode.mine.wire}   ·   Phone shows: ${mode.theirs.wire}",
              style = MaterialTheme.typography.bodyMedium,
              modifier = Modifier.padding(top = 12.dp),
            )
            OutlinedButton(onClick = { AppGraph.setMode(mode.swapped()) }) { Text("Swap") }
          }
        }
      }
      if (mode is Mode.Conversation) item {
        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
          Switch(checked = st.lensOriginal, onCheckedChange = { AppGraph.setLensOriginal(it) })
          Text("Show original on glasses", modifier = Modifier.padding(top = 12.dp))
        }
      }
      item {
        val live by AppGraph.liveText.collectAsStateWithLifecycle()
        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
          Switch(checked = live, onCheckedChange = { AppGraph.setLiveText(it) })
          Column(Modifier.padding(top = 4.dp)) {
            Text("Live text while someone talks")
            Text(
              if (live) "Updates while they talk. Uses about twice the battery for speech and translation."
              else "Off saves battery: each sentence appears once, when they pause.",
              style = MaterialTheme.typography.bodySmall,
            )
          }
        }
      }
      item {
        val live by AppGraph.liveText.collectAsStateWithLifecycle()
        val every by AppGraph.liveTextEvery.collectAsStateWithLifecycle()
        if (live) Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
          Text("Update every", Modifier.padding(top = 12.dp))
          FilterChip(selected = every == 2f, onClick = { AppGraph.setLiveTextEvery(2f) }, label = { Text("2 s") })
          FilterChip(selected = every == 4f, onClick = { AppGraph.setLiveTextEvery(4f) }, label = { Text("4 s (less battery)") })
        }
      }
      item {
        val gate by AppGraph.quietGate.collectAsStateWithLifecycle()
        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
          Switch(checked = gate, onCheckedChange = { AppGraph.setQuietGate(it) })
          Column(Modifier.padding(top = 4.dp)) {
            Text("Skip noise removal when it's quiet")
            Text(
              "Saves battery between sentences. Turn off if the start of quiet speech gets missed.",
              style = MaterialTheme.typography.bodySmall,
            )
          }
        }
      }
      if (mode is Mode.Conversation) item { ConversationPanel(st.history, st.interims) }
      item {
        Card(Modifier.fillMaxWidth()) {
          Column(Modifier.padding(12.dp)) {
            Mono("service   ${if (running) "running, ws://127.0.0.1:$PORT" else "stopped"}")
            Mono("stt       ${st.engine}")
            Mono("mt        ${st.translator}")
            Mono("clients   ${st.clients}")
            Mono("live mics ${st.liveSources.joinToString { it.label() }.ifEmpty { "-" }}")
            st.inputBytesPerSec.forEach { (s, bps) -> Mono("  ${s.label()}: $bps B/s (${bps / 2} Hz if s16 mono)") }
            if (mode is Mode.Conversation) Mono("duplicates dropped: ${st.droppedCrossTalk}")
            Mono("memory    PSS ${res.pssMb} MB, Java heap ${res.heapMb} MB")
            Mono("cpu       ${res.cpuPct}% of one core")
            Mono("denoise   ${st.denoiser}")
            Mono("voices    ${if (st.voiceModel == "off") "off" else "on"}, lens: ${st.focus ?: "everyone"} (hidden ${st.hiddenByFocus}), noise dropped ${st.droppedAsNoise}")
            Mono("heat      thermal ${st.thermal}${if (st.thermal >= 2) " (hot: fewer live updates)" else ""}")
          }
        }
      }
      item { LabCard() }
      item { ModelsCard() }
      item { DiagnosticsCard() }
      st.partials.forEach { (s, p) -> item(key = "partial-${s.name}") { Text("${s.label()}: $p", style = MaterialTheme.typography.titleMedium) } }
      items(st.history.reversed(), key = { it.id }) { u ->
        Card(Modifier.fillMaxWidth()) {
          Column(Modifier.padding(12.dp)) {
            Mono("#${u.id} ${u.source.label()}  ${u.from.wire}→${u.to.wire}  for ${u.audience.wire}${u.speaker?.let { "  · $it" } ?: ""}")
            u.levelDiffDb?.let { d ->
              Mono("glasses−phone ${"%+.1f".format(d)} dB")
            }
            Text(u.text, style = MaterialTheme.typography.bodyLarge)
            Text(u.translation, style = MaterialTheme.typography.titleMedium, color = MaterialTheme.colorScheme.primary)
            u.timing?.let {
              Mono("audio ${it.audioMs} ms | EOS→text ${it.eosToTextMs} ms | text→MT ${it.textToMtMs} ms | total ${it.totalMs} ms")
            }
          }
        }
      }
      item { Text("Log", style = MaterialTheme.typography.titleSmall) }
      items(log.reversed()) { Mono(it) }
    }
  }
}

/**
 * Face-to-face view. Top, LARGE: the translation of what the wearer said, for the other person to read on the phone.
 * Below: what the other person said, translated (the wearer mainly reads that on the lens).
 */
@Composable
private fun ConversationPanel(history: List<Utterance>, interims: Map<Audience, Interim>) {
  // while someone is still talking, the live (streaming) translation replaces the last final
  val forThem = interims[Audience.PHONE]?.let { it.translation to it.text } ?: history.lastOrNull { it.audience == Audience.PHONE }?.let { it.translation to it.text }
  fun who(s: String?) = s?.let { "$it: " } ?: ""
  val forMe = interims[Audience.LENS]?.let { who(it.speaker) + it.translation to it.text }
    ?: history.lastOrNull { it.audience == Audience.LENS }?.let { who(it.speaker) + it.translation to it.text }
  Card(Modifier.fillMaxWidth()) {
    Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
      Text(forThem?.first?.ifEmpty { "…" } ?: "…", fontSize = 30.sp, lineHeight = 36.sp)
      forThem?.let { Text(it.second, style = MaterialTheme.typography.bodySmall) }
      HorizontalDivider()
      Text(forMe?.first?.ifEmpty { "…" } ?: "…", style = MaterialTheme.typography.titleMedium, color = MaterialTheme.colorScheme.primary)
      forMe?.let { Text(it.second, style = MaterialTheme.typography.bodySmall) }
    }
  }
}

/**
 * Problems that make the app silently useless get a red banner with a one-tap fix (Nick: "remind the user they
 * failed to load a model").
 */
@Composable
private fun WarningsBanner(st: PipelineState) {
  val status by AppGraph.modelStatus.collectAsStateWithLifecycle()
  val active by AppGraph.activeStt.collectAsStateWithLifecycle()
  val sttMissing = active == null && !st.engine.startsWith("loading")
  val mtMissing = st.translator == NoTranslation.name
  if (!sttMissing && !mtMissing) return
  Card(
    Modifier.fillMaxWidth(),
    colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.errorContainer),
  ) {
    Column(Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
      if (sttMissing) {
        val parakeet = ModelCatalog.parakeetV3
        Text("No speech model loaded: nothing you say will be transcribed.", color = MaterialTheme.colorScheme.onErrorContainer)
        if (status[parakeet.id] == ModelStatus.Ready) Button(onClick = { AppGraph.useStt(parakeet) }) { Text("Load Parakeet") }
        else Button(onClick = { AppGraph.download(listOf(parakeet)) { AppGraph.useStt(parakeet) } }) { Text("Download Parakeet (672 MB)") }
      }
      if (mtMissing) {
        Text("No translation model loaded.", color = MaterialTheme.colorScheme.onErrorContainer)
        val ready = ModelCatalog.mtSets.firstOrNull { set -> set.specs.all { status[it.id] == ModelStatus.Ready } }
        if (ready != null) Button(onClick = { AppGraph.useTranslation(ready) }) { Text("Load ${ready.label.lowercase()} translation") }
        else Button(onClick = { AppGraph.downloadTranslation(ModelCatalog.better) }) {
          Text("Download translation (${ModelCatalog.better.totalBytes / 1_000_000} MB, over WireGuard)")
        }
      }
    }
  }
}

/**
 * 0.4.5 restaurant-noise switches: live noise removal, the phone mic's Android processing, and a 30 s raw sample
 * for comparing every setting afterwards on the dev box (tools/noise-ab).
 */
@Composable
private fun NoiseCard(running: Boolean) {
  val status by AppGraph.modelStatus.collectAsStateWithLifecycle()
  val dn by AppGraph.denoise.collectAsStateWithLifecycle()
  val voiceCall by AppGraph.micVoiceCall.collectAsStateWithLifecycle()
  val rec by AppGraph.recorder.status.collectAsStateWithLifecycle()
  Card(Modifier.fillMaxWidth()) {
    Column(Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
      Text("Noise (test switches)", style = MaterialTheme.typography.titleSmall)
      Text(
        "Noise removal (cleans each mic before speech detection). DPDFNet2 = best in the restaurant test, more heat; " +
          "GTCRN = lighter.",
        style = MaterialTheme.typography.bodyMedium,
      )
      Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
        FilterChip(selected = dn == null, onClick = { AppGraph.setDenoise(null) }, label = { Text("Off") })
        listOf(ModelCatalog.dpdfnet2, ModelCatalog.gtcrn).forEach { spec ->
          val s = status[spec.id] ?: ModelStatus.Missing
          val label = when (s) {
            is ModelStatus.Downloading -> "${spec.id} ${s.done * 100 / maxOf(s.total, 1)}%"
            is ModelStatus.Failed -> "${spec.id} (retry)"
            ModelStatus.Missing -> "${spec.id} (get ${maxOf(1, spec.totalBytes / 1_000_000)} MB)"
            ModelStatus.Ready -> spec.id
          }
          FilterChip(
            selected = dn == spec.id,
            onClick = { if (s == ModelStatus.Ready) AppGraph.setDenoise(spec) else AppGraph.download(listOf(spec)) { AppGraph.setDenoise(spec) } },
            label = { Text(label) },
          )
        }
      }
      Text("Phone mic", style = MaterialTheme.typography.bodyMedium)
      Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
        FilterChip(selected = !voiceCall, onClick = { AppGraph.setMicVoiceCall(false) }, label = { Text("Speech (raw)") })
        FilterChip(selected = voiceCall, onClick = { AppGraph.setMicVoiceCall(true) }, label = { Text("Voice call (Android cleaning)") })
      }
      Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
        OutlinedButton(enabled = running && !rec.startsWith("recording"), onClick = { AppGraph.startRecording() }) { Text("Record 30 s sample") }
      }
      if (rec.isNotEmpty()) Mono(rec)
      Text(
        "Saves the raw audio of each live mic to Download/G2Translator on this phone. Nothing is uploaded. " +
          "Delete the files after sending them.",
        style = MaterialTheme.typography.bodySmall,
      )
    }
  }
}

/** Phone hot (Android thermal status >= moderate): it slows the processor, so the app does less live work. */
/**
 * 0.4.7 "who is talking": save voices (pick out one person in a crowd), label lines on the lens, optionally show
 * only one saved voice there. Voiceprints stay in this app's private storage.
 */
@Composable
private fun VoicesCard(st: PipelineState, running: Boolean) {
  val status by AppGraph.modelStatus.collectAsStateWithLifecycle()
  val on by AppGraph.voiceOn.collectAsStateWithLifecycle()
  val voices by AppGraph.voices.collectAsStateWithLifecycle()
  var name by remember { mutableStateOf("") }
  var me by remember { mutableStateOf(false) }
  var fromPhone by remember { mutableStateOf(false) }
  Card(Modifier.fillMaxWidth()) {
    Column(Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
      Text("Who is talking", style = MaterialTheme.typography.titleSmall)
      val ms = status[ModelCatalog.voice.id] ?: ModelStatus.Missing
      Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
        Switch(checked = on && ms == ModelStatus.Ready, onCheckedChange = { AppGraph.setVoiceOn(it) })
        Text(
          when (ms) {
            is ModelStatus.Downloading -> "downloading voice model ${ms.done * 100 / maxOf(ms.total, 1)}%"
            ModelStatus.Missing -> "Recognise voices (downloads ${ModelCatalog.voice.totalBytes / 1_000_000} MB)"
            is ModelStatus.Failed -> "voice model download failed: tap to retry"
            ModelStatus.Ready -> if (st.voiceModel == "off") "Recognise voices" else "Recognising voices"
          },
          modifier = Modifier.padding(top = 12.dp),
        )
      }
      if (st.voiceModel == "off") return@Column
      Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
        Switch(checked = st.speakerLabels, onCheckedChange = { AppGraph.setSpeakerLabels(it) })
        Text("Names on the glasses (\"Ju: …\")", modifier = Modifier.padding(top = 12.dp))
      }
      voices.forEach { v ->
        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
          Text("${v.name}${if (v.me) " (me)" else ""} · ${v.seconds.toInt()} s", modifier = Modifier.padding(top = 12.dp))
          OutlinedButton(onClick = { AppGraph.deleteVoice(v.name) }) { Text("Delete") }
        }
      }
      val others = voices.filter { !it.me }
      if (others.isNotEmpty()) {
        Text("Glasses show", style = MaterialTheme.typography.bodyMedium)
        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
          FilterChip(selected = st.focus == null, onClick = { AppGraph.setFocus(null) }, label = { Text("Everyone") })
          others.forEach { v -> FilterChip(selected = st.focus == v.name, onClick = { AppGraph.setFocus(v.name) }, label = { Text("Only ${v.name}") }) }
        }
      }
      HorizontalDivider()
      val en = st.enrolling
      if (en != null) {
        Text("Recording ${en.name}'s voice from the ${en.source.label()}: ${en.seconds.toInt()} of ${en.target.toInt()} s of speech")
        LinearProgressIndicator(progress = { (en.seconds / en.target).coerceIn(0f, 1f) }, modifier = Modifier.fillMaxWidth())
        Text("Only that person should talk (reading something aloud works). Quieter is better.", style = MaterialTheme.typography.bodySmall)
        OutlinedButton(onClick = { AppGraph.cancelVoiceRecording() }) { Text("Cancel") }
      } else {
        Text("Add a voice", style = MaterialTheme.typography.bodyMedium)
        OutlinedTextField(value = name, onValueChange = { name = it.take(12) }, singleLine = true, label = { Text("Name shown on the glasses") })
        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
          Checkbox(checked = me, onCheckedChange = { me = it })
          Text("This is me", modifier = Modifier.padding(top = 12.dp))
        }
        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
          FilterChip(selected = !fromPhone, onClick = { fromPhone = false }, label = { Text("Glasses mic") })
          FilterChip(selected = fromPhone, onClick = { fromPhone = true }, label = { Text("Phone mic") })
        }
        Button(
          enabled = running && name.isNotBlank(),
          onClick = { AppGraph.startVoiceRecording(name, me, if (fromPhone) Source.PHONE_MIC else Source.GLASSES_WS); name = ""; me = false },
        ) { Text("Record 15 s of speech") }
        Text(
          "Record on the mic you'll use at the table. A voice with the same name replaces the old one. Voices stay on " +
            "this phone and are never in the report.",
          style = MaterialTheme.typography.bodySmall,
        )
      }
    }
  }
}

@Composable
private fun HeatBanner(level: Int) {
  val name = listOf("none", "light", "moderate", "severe", "critical", "emergency", "shutdown").getOrElse(level) { "$level" }
  Card(Modifier.fillMaxWidth(), colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.tertiaryContainer)) {
    Text(
      "Phone is hot ($name). Live text updates less often so translation keeps up. Take the phone out of your " +
        "pocket or off the charger to cool it.",
      modifier = Modifier.padding(12.dp),
      color = MaterialTheme.colorScheme.onTertiaryContainer,
    )
  }
}

/** Is each mic really delivering audio? Level bars from the actual samples, plus what the glasses client reports. */
@Composable
private fun MicsCard(st: PipelineState, phoneMicOn: Boolean, running: Boolean) {
  Card(Modifier.fillMaxWidth()) {
    Column(Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
      MicRow("Phone mic", if (!running) "service stopped" else if (phoneMicOn) "on" else "off", st.levelsDb[Source.PHONE_MIC])
      val glassesState = when {
        !running -> "service stopped"
        st.clients == 0 -> "not connected (open Translator Probe on the glasses)"
        st.glassesMic == null -> "connected, mic state unknown (old probe?)"
        else -> "connected, mic ${st.glassesMic}"
      }
      MicRow("Glasses", glassesState, st.levelsDb[Source.GLASSES_WS])
      if (st.mode is Mode.Single && Source.PHONE_MIC in st.liveSources && Source.GLASSES_WS in st.liveSources) {
        Text(
          "Single mode with both mics: every sentence is recognised twice (double work, repeats). One mic is enough: " +
            "turn the phone mic off.",
          color = MaterialTheme.colorScheme.error,
          style = MaterialTheme.typography.bodyMedium,
        )
      }
      if (running && st.clients > 0 && Source.GLASSES_WS !in st.liveSources) {
        Text(
          "Glasses connected but NO audio arriving.",
          color = MaterialTheme.colorScheme.error,
          style = MaterialTheme.typography.bodyMedium,
        )
      }
    }
  }
}

@Composable
private fun MicRow(name: String, state: String, db: Int?) {
  Column {
    Text("$name: $state", style = MaterialTheme.typography.bodyMedium)
    // -60 dBFS (quiet room) .. 0 dBFS (clipping); no bar at all = no samples in the last second
    if (db != null) {
      Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
        LinearProgressIndicator(
          progress = { ((db + 60).coerceIn(0, 60)) / 60f },
          modifier = Modifier.weight(1f).padding(top = 8.dp),
        )
        Mono("$db dB")
      }
    } else {
      Mono("no audio")
    }
  }
}

/** Why the app last died (Android's own record) + one tap to copy a full report for pasting into chat. */
@Composable
private fun DiagnosticsCard() {
  val ctx = LocalContext.current
  val exits = remember { Diagnostics.lastExitsSummary() }
  Card(Modifier.fillMaxWidth()) {
    Column(Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
      Text("Diagnostics", style = MaterialTheme.typography.titleSmall)
      exits.lines().filter { it.isNotBlank() && !it.startsWith(" ") }.take(3).forEach { Mono(it.take(140)) }
      Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
        OutlinedButton(onClick = {
          ctx.getSystemService(ClipboardManager::class.java).setPrimaryClip(ClipData.newPlainText("G2 Translator report", Diagnostics.report()))
          Toast.makeText(ctx, "Report copied", Toast.LENGTH_SHORT).show()
        }) { Text("Copy report") }
        OutlinedButton(onClick = {
          val send = Intent(Intent.ACTION_SEND).setType("text/plain").putExtra(Intent.EXTRA_TEXT, Diagnostics.report())
          ctx.startActivity(Intent.createChooser(send, "Share report"))
        }) { Text("Share report") }
      }
    }
  }
}

/** Speech-to-text models: one-time download (pinned + SHA-256 checked), then pick which one the pipeline uses. */
@Composable
private fun ModelsCard() {
  val status by AppGraph.modelStatus.collectAsStateWithLifecycle()
  val active by AppGraph.activeStt.collectAsStateWithLifecycle()
  Card(Modifier.fillMaxWidth()) {
    Column(Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
      val thr by AppGraph.vadThreshold.collectAsStateWithLifecycle()
      Text("Voice detector sensitivity (lower = catches more in noise, and more noise)", style = MaterialTheme.typography.bodyMedium)
      Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
        listOf(0.5f to "0.5 normal", 0.4f to "0.4", 0.3f to "0.3 noisy").forEach { (t, label) ->
          FilterChip(selected = thr == t, onClick = { AppGraph.setVadThreshold(t) }, label = { Text(label) })
        }
      }
      Text("Speech-to-text model", style = MaterialTheme.typography.titleSmall)
      Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
        FilterChip(selected = active == null, onClick = { AppGraph.useStub() }, label = { Text("stub (no model)") })
      }
      val vad = status[ModelCatalog.sileroVad.id]
      if (vad is ModelStatus.Downloading || vad is ModelStatus.Failed) Mono("Silero VAD: ${vad.describe()}")
      TranslationRow(status)
      ModelCatalog.stt.forEach { spec ->
        val s = status[spec.id] ?: ModelStatus.Missing
        Text("${spec.label} · ${spec.totalBytes / 1_000_000} MB · ${spec.license}", style = MaterialTheme.typography.bodyMedium)
        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
          when (s) {
            ModelStatus.Ready -> {
              FilterChip(selected = active == spec.id, onClick = { AppGraph.useStt(spec) }, label = { Text("use") })
              OutlinedButton(onClick = { AppGraph.remove(spec) }) { Text("delete") }
            }
            is ModelStatus.Downloading -> {
              Mono(s.describe())
              OutlinedButton(onClick = { AppGraph.cancelDownloads() }) { Text("cancel") }
            }
            is ModelStatus.Failed -> {
              Mono(s.describe())
              Button(onClick = { AppGraph.download(spec) }) { Text("retry") }
            }
            ModelStatus.Missing -> Button(onClick = { AppGraph.download(spec) }) { Text("download") }
          }
        }
      }
    }
  }
}

/**
 * Translation (0.4.8): Better = tc-bible-big (clearer, ~700 MB), Fast = the old Opus-MT sped up ~3x (~300 MB),
 * Original = what 0.4.7 downloaded. Better/Fast come from the lab Gitea, so the phone needs WireGuard to download.
 */
@Composable
private fun TranslationRow(status: Map<String, ModelStatus>) {
  val choice by AppGraph.mtChoice.collectAsStateWithLifecycle()
  val loaded by AppGraph.mtLoaded.collectAsStateWithLifecycle()
  val threads by AppGraph.mtThreads.collectAsStateWithLifecycle()
  Text("Translation model", style = MaterialTheme.typography.titleSmall)
  Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
    ModelCatalog.mtSets.forEach { set ->
      FilterChip(selected = choice == set.id, onClick = { AppGraph.chooseTranslation(set) }, label = { Text(set.label) })
    }
  }
  ModelCatalog.mtSets.forEach { set ->
    val all = set.specs.map { status[it.id] ?: ModelStatus.Missing }
    val dl = all.filterIsInstance<ModelStatus.Downloading>().firstOrNull()
    val failed = all.filterIsInstance<ModelStatus.Failed>().firstOrNull()
    val ready = all.all { it == ModelStatus.Ready }
    if (set.id != choice && !ready && dl == null && failed == null) return@forEach
    Text("${set.label}: ${set.engineName} · ${set.totalBytes / 1_000_000} MB · ${set.enPt.license}", style = MaterialTheme.typography.bodyMedium)
    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
      when {
        ready -> {
          Mono(if (loaded == set.id) "in use" else "downloaded")
          OutlinedButton(onClick = { AppGraph.removeTranslation(set) }) { Text("delete") }
        }
        dl != null -> {
          Mono(dl.describe())
          OutlinedButton(onClick = { AppGraph.cancelDownloads() }) { Text("cancel") }
        }
        failed != null -> {
          Mono(failed.describe())
          Button(onClick = { AppGraph.downloadTranslation(set) }) { Text("retry") }
        }
        else -> Button(onClick = { AppGraph.downloadTranslation(set) }) { Text("download") }
      }
    }
  }
  Text("Translator threads (compare the \"mt … ms\" lines in the report)", style = MaterialTheme.typography.bodyMedium)
  Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
    listOf(1, 2, 4).forEach { n -> FilterChip(selected = threads == n, onClick = { AppGraph.setMtThreads(n) }, label = { Text("$n") }) }
  }
}

private fun ModelStatus.describe(): String = when (this) {
  ModelStatus.Missing -> "not downloaded"
  ModelStatus.Ready -> "ready"
  is ModelStatus.Downloading -> "downloading ${done * 100 / maxOf(total, 1)}% (${done / 1_000_000}/${total / 1_000_000} MB)"
  is ModelStatus.Failed -> "failed: ${message.take(120)}"
}

@Composable
private fun Mono(s: String) = Text(s, fontFamily = FontFamily.Monospace, fontSize = 12.sp)

private fun Source.label() = when (this) {
  Source.PHONE_MIC -> "phone mic"
  Source.GLASSES_WS -> "glasses (WebSocket)"
}

data class ResourceUsage(val pssMb: Int = 0, val heapMb: Int = 0, val cpuPct: Int = 0)

/**
 * Polls this process's memory and CPU for the debug card, every 5 s and only while the app is on screen (0.6.2).
 * It ran once a second for as long as the activity existed, screen off included: Debug.getPss() walks every mapping
 * of ~1.8 GB of models, and the 12-30 log showed the main thread at 17% of a core with the glasses disconnected.
 */
@Composable
private fun rememberResourceUsage(): ResourceUsage {
  var usage by remember { mutableStateOf(ResourceUsage()) }
  val lifecycle = LocalLifecycleOwner.current.lifecycle
  LaunchedEffect(lifecycle) {
    lifecycle.repeatOnLifecycle(Lifecycle.State.RESUMED) {
      var lastCpu = Process.getElapsedCpuTime()
      var lastWall = SystemClock.elapsedRealtime()
      while (true) {
        delay(5000)
        val cpu = Process.getElapsedCpuTime()
        val wall = SystemClock.elapsedRealtime()
        val rt = Runtime.getRuntime()
        usage = ResourceUsage(
          pssMb = (Debug.getPss() / 1024).toInt(),
          heapMb = ((rt.totalMemory() - rt.freeMemory()) / (1024 * 1024)).toInt(),
          cpuPct = if (wall > lastWall) ((cpu - lastCpu) * 100 / (wall - lastWall)).toInt() else 0,
        )
        lastCpu = cpu
        lastWall = wall
      }
    }
  }
  return usage
}

/** Lab speech server (0.6.0): where, the token, and when to use it. */
@Composable
private fun LabCard() {
  val url by AppGraph.labUrl.collectAsStateWithLifecycle()
  val token by AppGraph.labToken.collectAsStateWithLifecycle()
  val mode by AppGraph.labMode.collectAsStateWithLifecycle()
  var u by remember(url) { mutableStateOf(url) }
  var t by remember(token) { mutableStateOf(token) }
  Card(Modifier.fillMaxWidth()) {
    Column(Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
      Text("Lab speech server", style = MaterialTheme.typography.titleSmall)
      Text(
        "Speech recognition on a home server's GPU when it answers as fast as the phone: saves battery. " +
          "Falls back to the phone at once if it is slow or unreachable.",
        style = MaterialTheme.typography.bodySmall,
      )
      OutlinedTextField(value = u, onValueChange = { u = it }, singleLine = true, label = { Text("Server URL") })
      OutlinedTextField(value = t, onValueChange = { t = it }, singleLine = true, label = { Text("Token") },
        visualTransformation = androidx.compose.ui.text.input.PasswordVisualTransformation())
      Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
        FilterChip(selected = mode == "off", onClick = { AppGraph.setLab(u, t, "off") }, label = { Text("Off") })
        FilterChip(selected = mode == "wifi", onClick = { AppGraph.setLab(u, t, "wifi") }, label = { Text("Wi-Fi only") })
        FilterChip(selected = mode == "always", onClick = { AppGraph.setLab(u, t, "always") }, label = { Text("Always") })
      }
      if (u != url || t != token) Button(onClick = { AppGraph.setLab(u, t, mode) }) { Text("Save") }
    }
  }
}

