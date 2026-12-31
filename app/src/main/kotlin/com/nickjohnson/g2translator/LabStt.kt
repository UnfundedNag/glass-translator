package com.nickjohnson.g2translator

import android.os.SystemClock
import com.nickjohnson.g2translator.core.PathChooser
import com.nickjohnson.g2translator.core.RemoteResult
import com.nickjohnson.g2translator.core.RemoteStt
import java.net.HttpURLConnection
import java.net.URL
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import java.util.concurrent.TimeoutException
import org.json.JSONObject

/**
 * Lab speech server client: sends an utterance (16 kHz 16-bit PCM) to a GPU server that runs the same Parakeet model
 * (server/stt_server.py: 20-45 ms for up to 9 s of audio on an RTX 3090) and returns the text.
 * Settings: server URL, token, and when to use it (off / Wi-Fi only / always). [PathChooser] decides per utterance and
 * sets a deadline; a late or failed answer is dropped, the phone decodes that sentence, and the lab is benched with
 * lazy rechecks (5, 10, 30, 120 s) by [LabProbe].
 */
object LabStt : RemoteStt {
  val chooser = PathChooser()
  private val io = Executors.newCachedThreadPool { r -> Thread(r, "labstt").apply { isDaemon = true } }
  @Volatile var labDecodes = 0
  @Volatile var phoneDecodes = 0

  /** "lab decodes 30/34" since the last status line, or "" when the lab path is off */
  fun usage(): String {
    if (!configured()) return ""
    val s = "lab decodes $labDecodes/${labDecodes + phoneDecodes}" +
      if (chooser.benched(SystemClock.elapsedRealtime())) " (benched)" else ""
    labDecodes = 0
    phoneDecodes = 0
    return s
  }

  fun configured() = AppGraph.labMode.value != "off" && AppGraph.labUrl.value.isNotBlank() && AppGraph.labToken.value.isNotBlank()

  override fun phoneDone(audioMs: Long, ms: Long) {
    phoneDecodes++
    chooser.phoneDone(audioMs, ms)
  }

  override fun transcribe(samples: FloatArray, audioMs: Long): RemoteResult? {
    if (!LabProbe.allowedHere(AppGraph.context())) return null
    val now = SystemClock.elapsedRealtime()
    if (!chooser.useLab(audioMs, now)) return null
    val deadline = chooser.deadlineMs(audioMs)
    val pcm = ByteArray(samples.size * 2)
    for (i in samples.indices) {
      val v = (samples[i] * 32768f).toInt().coerceIn(-32768, 32767)
      pcm[2 * i] = v.toByte()
      pcm[2 * i + 1] = (v shr 8).toByte()
    }
    val t0 = System.nanoTime()
    var conn: HttpURLConnection? = null
    val job = io.submit<String> {
      val c = URL(AppGraph.labUrl.value.trim().trimEnd('/') + "/stt").openConnection() as HttpURLConnection
      conn = c
      c.connectTimeout = 3000
      c.readTimeout = 5000
      c.requestMethod = "POST"
      c.doOutput = true
      c.setRequestProperty("Authorization", "Bearer " + AppGraph.labToken.value.trim())
      c.setRequestProperty("Content-Type", "application/octet-stream")
      c.setFixedLengthStreamingMode(pcm.size)
      try {
        c.outputStream.use { it.write(pcm) }
        if (c.responseCode != 200) error("HTTP ${c.responseCode}")
        c.inputStream.use { it.readBytes() }.decodeToString()
      } finally {
        c.disconnect()
      }
    }
    return try {
      val j = JSONObject(job.get(deadline, TimeUnit.MILLISECONDS))
      val total = (System.nanoTime() - t0) / 1_000_000
      val server = j.optLong("ms")
      labDecodes++
      chooser.labDone(audioMs, total, server, SystemClock.elapsedRealtime())?.let { bench(it, "slow (${total} ms)") }
      RemoteResult(j.optString("text").trim(), total, server)
    } catch (e: Exception) {
      job.cancel(true)
      conn?.disconnect()                     // unblocks a request stuck on the network
      val why = if (e is TimeoutException) "no answer in $deadline ms" else (e.cause ?: e).let { "${it.javaClass.simpleName}: ${it.message?.take(50)}" }
      bench(chooser.strike(SystemClock.elapsedRealtime()), why)
      null
    }
  }

  private fun bench(delayMs: Long, why: String) {
    AppGraph.log("lab speech server $why: phone decodes, recheck in ${delayMs / 1000} s")
    LabProbe.checkIn(delayMs)
  }
}
