package com.nickjohnson.g2translator

import android.content.ContentValues
import android.content.Context
import android.os.Environment
import android.provider.MediaStore
import com.nickjohnson.g2translator.core.SAMPLE_RATE
import com.nickjohnson.g2translator.core.Source
import java.io.OutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.time.LocalDateTime
import java.time.format.DateTimeFormatter
import kotlinx.coroutines.flow.MutableStateFlow

/**
 * "Record 30 s" (0.4.5 noise test): keeps the RAW audio of every live mic (before noise removal) for [seconds] and
 * saves one WAV per mic to Download/G2Translator on the phone, so the same restaurant noise can be replayed through
 * every setting on the dev box (tools/noise-ab). Nothing is uploaded; Nick sends the files himself and deletes them after.
 */
class SampleRecorder(private val seconds: Int = 30) {
  /** what the UI shows: "", "recording 12 s…", "saved: …" or an error */
  val status = MutableStateFlow("")

  private val lock = Any()
  private var active = false
  private var startedNs = 0L
  private var settings = ""
  private val bufs = LinkedHashMap<Source, ShortArray>()
  private val lens = HashMap<Source, Int>()
  private var lastShownSec = -1

  /** [settings] = the switches in effect, written to the log next to the file names */
  fun start(settings: String, nowNs: Long = System.nanoTime()) = synchronized(lock) {
    bufs.clear(); lens.clear()
    this.settings = settings
    startedNs = nowNs
    lastShownSec = -1
    active = true
    status.value = "recording 0 s…"
  }

  /** Pipeline thread, every audio chunk. Returns the finished recording once [seconds] have passed, else null. */
  fun feed(source: Source, samples: ShortArray, nowNs: Long): Map<Source, ShortArray>? = synchronized(lock) {
    if (!active) return null
    val cap = seconds * SAMPLE_RATE
    val buf = bufs.getOrPut(source) { ShortArray(cap) }
    val len = lens[source] ?: 0
    val n = minOf(samples.size, cap - len)
    if (n > 0) System.arraycopy(samples, 0, buf, len, n)
    lens[source] = len + n
    val elapsed = ((nowNs - startedNs) / 1_000_000_000L).toInt()
    if (elapsed != lastShownSec) { lastShownSec = elapsed; status.value = "recording $elapsed s…" }
    if (elapsed < seconds) return null
    active = false
    return bufs.mapValues { (s, b) -> b.copyOf(lens[s] ?: 0) }
  }

  fun settings() = synchronized(lock) { settings }

  /** Writes one WAV per mic into Download/G2Translator; returns the file names. IO thread. */
  fun save(ctx: Context, rec: Map<Source, ShortArray>): List<String> {
    val stamp = LocalDateTime.now().format(DateTimeFormatter.ofPattern("yyyyMMdd-HHmmss"))
    return rec.filterValues { it.isNotEmpty() }.map { (source, pcm) ->
      val name = "g2t-$stamp-${source.wire}.wav"
      val values = ContentValues().apply {
        put(MediaStore.Downloads.DISPLAY_NAME, name)
        put(MediaStore.Downloads.MIME_TYPE, "audio/wav")
        put(MediaStore.Downloads.RELATIVE_PATH, Environment.DIRECTORY_DOWNLOADS + "/G2Translator")
        put(MediaStore.Downloads.IS_PENDING, 1)
      }
      val r = ctx.contentResolver
      val uri = r.insert(MediaStore.Downloads.EXTERNAL_CONTENT_URI, values) ?: error("cannot create $name")
      r.openOutputStream(uri)!!.use { writeWav(it, pcm) }
      values.clear()
      values.put(MediaStore.Downloads.IS_PENDING, 0)
      r.update(uri, values, null, null)
      "$name (${"%.1f".format(pcm.size.toFloat() / SAMPLE_RATE)} s)"
    }
  }

  companion object {
    /** 16 kHz mono s16le WAV */
    fun writeWav(out: OutputStream, pcm: ShortArray) {
      val data = pcm.size * 2
      val h = ByteBuffer.allocate(44).order(ByteOrder.LITTLE_ENDIAN)
      h.put("RIFF".toByteArray()); h.putInt(36 + data); h.put("WAVE".toByteArray())
      h.put("fmt ".toByteArray()); h.putInt(16); h.putShort(1); h.putShort(1)
      h.putInt(SAMPLE_RATE); h.putInt(SAMPLE_RATE * 2); h.putShort(2); h.putShort(16)
      h.put("data".toByteArray()); h.putInt(data)
      out.write(h.array())
      val b = ByteBuffer.allocate(data).order(ByteOrder.LITTLE_ENDIAN)
      for (s in pcm) b.putShort(s)
      out.write(b.array())
    }
  }
}
