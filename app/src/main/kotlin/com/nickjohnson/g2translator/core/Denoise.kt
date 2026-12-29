package com.nickjohnson.g2translator.core

import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit

/** Streaming noise removal for one mic (keeps state between chunks). Used from one thread only. */
interface Denoiser {
  val name: String
  /** 16 kHz mono floats in, cleaned floats out (a streaming model may hold back a few ms) */
  fun run(samples: FloatArray): FloatArray
  fun close() {}
}

/**
 * Noise removal OFF the pipeline thread (0.4.6). 0.4.5 ran it inside the engine on the single pipeline thread: on the
 * phone GTCRN took ~200 ms per second of audio per mic (2.5x the dev box), and with both mics recognition fell up to 10.8 s
 * behind. Now each mic gets its own thread and denoiser; cleaned audio goes on to the pipeline via [sink].
 * If a mic's thread falls more than [maxLagNs] behind (a hot phone, a heavy model) that chunk passes through raw, so
 * the delay can never grow without bound; the log line says how often that happened.
 */
class DenoiseStage(
  private val make: () -> Denoiser,
  private val sink: (Source, ShortArray, Long) -> Unit,
  private val log: (String) -> Unit = {},
  private val clock: () -> Long = System::nanoTime,
  private val maxLagNs: Long = 2_000_000_000L,
) {
  private class Lane(val source: Source, val exec: ExecutorService) {
    var denoiser: Denoiser? = null
    var failed = false
    var busyNs = 0L
    var samples = 0L
    var raw = 0
    var maxLagNs = 0L
  }

  @Volatile private var closed = false
  private val lanes = HashMap<Source, Lane>()
  var name = "?"
    private set

  /** Any thread (mic thread / WebSocket thread). [queuedNs] = when the chunk arrived. */
  fun submit(source: Source, samples: ShortArray, queuedNs: Long) {
    if (closed) return
    val lane = synchronized(lanes) {
      lanes.getOrPut(source) {
        Lane(source, Executors.newSingleThreadExecutor { r -> Thread(r, "denoise-${source.wire}").apply { isDaemon = true } })
      }
    }
    lane.exec.execute { process(lane, samples, queuedNs) }
  }

  private fun process(lane: Lane, samples: ShortArray, queuedNs: Long) {
    if (closed) return
    val start = clock()
    val lag = start - queuedNs
    lane.maxLagNs = maxOf(lane.maxLagNs, lag)
    val d = lane.denoiser ?: if (lane.failed) null else try {
      make().also { lane.denoiser = it; name = it.name }
    } catch (t: Throwable) {
      lane.failed = true
      log("noise removal for ${lane.source.wire} failed to start, passing raw audio: $t")
      null
    }
    val out = if (d == null || lag > maxLagNs) {
      if (d != null) lane.raw++
      samples
    } else {
      val f = FloatArray(samples.size) { samples[it] / 32768f }
      val y = d.run(f)
      ShortArray(y.size) { (y[it] * 32768f).toInt().coerceIn(-32768, 32767).toShort() }
    }
    lane.busyNs += clock() - start
    lane.samples += samples.size
    if (lane.samples >= STATS_SAMPLES) {
      log("denoise ${lane.source.wire}: $name ${lane.busyNs / 1_000_000 * SAMPLE_RATE / lane.samples} ms per s of audio, " +
        "max wait ${lane.maxLagNs / 1_000_000} ms" + if (lane.raw > 0) ", ${lane.raw} chunks passed RAW (could not keep up)" else "")
      lane.busyNs = 0; lane.samples = 0; lane.raw = 0; lane.maxLagNs = 0
    }
    sink(lane.source, out, queuedNs)
  }

  /** Stop all lanes; each denoiser is released on its own thread after the chunks already queued. */
  fun close() {
    closed = true
    val all = synchronized(lanes) { lanes.values.toList().also { lanes.clear() } }
    for (l in all) {
      l.exec.execute { l.denoiser?.close(); l.denoiser = null }
      l.exec.shutdown()
    }
  }

  /** Test helper: wait until every lane has processed what was queued. */
  fun drain() {
    val all = synchronized(lanes) { lanes.values.toList() }
    for (l in all) l.exec.submit {}.get(10, TimeUnit.SECONDS)
  }

  companion object {
    /** one stats line per mic per ~10 s of audio */
    const val STATS_SAMPLES = 10L * SAMPLE_RATE
  }
}
