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
  /**
   * Quiet gate (0.5.2): noise removal ran on every frame, silence included. Each mic tracks its noise floor (the
   * level when nobody near is talking: follows drops at once, rises 1 dB per second). After [QUIET_MS] with nothing
   * [GATE_DB] above the floor the model is skipped and the audio passes 20 dB quieter (so the voice detector stays
   * quiet on background noise, as it would on cleaned audio); the first louder chunk turns the model back on.
   * Speech starts are kept by the engine's 0.5 s pre-roll, which holds the chunks before the voice detector fires.
   */
  private val quietGate: Boolean = false,
  /**
   * Lighter model to switch to when this one can't keep up (0.6.2). 12-30 log: DPDFNet2 took 0.92-1.09 s per second
   * of audio on a warm phone (thermal 2), the backlog reached 1-3 s and live text fell behind. After
   * [SLOW_WINDOWS] stats windows in a row at [slowMsPerS] or more (or any chunk passed raw) that mic switches to
   * [fallback] for the rest of the session; picking a noise setting again starts over.
   */
  private val fallback: (() -> Denoiser)? = null,
  private val slowMsPerS: Long = SLOW_MS_PER_S,
) {
  private class Lane(val source: Source, val exec: ExecutorService) {
    var denoiser: Denoiser? = null
    var failed = false
    var busyNs = 0L
    var samples = 0L
    var raw = 0
    var maxLagNs = 0L
    var floorDb = Double.NaN
    var quietMs = 0L
    var skipped = 0L
    var reopened = 0
    var slowWindows = 0
    var onFallback = false
  }

  /** name of the model switched to because the chosen one was too slow (null = none) */
  @Volatile var fellBackTo: String? = null
    private set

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
    val gated = quietGate && d != null && quiet(lane, samples)
    val out = if (gated) {
      lane.skipped += samples.size
      ShortArray(samples.size) { (samples[it] / 10).toShort() }
    } else if (d == null || lag > maxLagNs) {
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
      val msPerS = lane.busyNs / 1_000_000 * SAMPLE_RATE / lane.samples
      log("denoise ${lane.source.wire}: $name $msPerS ms per s of audio, " +
        "max wait ${lane.maxLagNs / 1_000_000} ms" + (if (lane.raw > 0) ", ${lane.raw} chunks passed RAW (could not keep up)" else "") +
        if (quietGate) ", quiet skip ${lane.skipped * 100 / lane.samples}% (reopened ${lane.reopened}x, floor ${"%.0f".format(lane.floorDb)} dB)" else "")
      val slow = msPerS >= slowMsPerS || lane.raw > 0
      lane.busyNs = 0; lane.samples = 0; lane.raw = 0; lane.maxLagNs = 0; lane.skipped = 0; lane.reopened = 0
      lane.slowWindows = if (slow) lane.slowWindows + 1 else 0
      if (fallback != null && !lane.onFallback && lane.denoiser != null && lane.slowWindows >= SLOW_WINDOWS) switchToFallback(lane, msPerS)
    }
    if (out.isNotEmpty()) sink(lane.source, out, queuedNs)
  }

  private fun switchToFallback(lane: Lane, msPerS: Long) {
    val f = fallback ?: return
    val old = lane.denoiser?.name ?: name
    lane.onFallback = true
    try {
      val d = f()
      lane.denoiser?.close()
      lane.denoiser = d
      name = d.name
      fellBackTo = d.name
      log("noise removal ${lane.source.wire}: $old too slow ($msPerS ms per s of audio), switched to ${d.name} for this session")
    } catch (t: Throwable) {
      log("noise removal ${lane.source.wire}: $old too slow but ${t.message ?: t} - keeping it")
    }
  }

  /** True while this mic has been quiet long enough to skip the model; updates the noise floor. */
  private fun quiet(lane: Lane, samples: ShortArray): Boolean {
    if (samples.isEmpty()) return lane.quietMs >= QUIET_MS
    var sum = 0.0
    for (x in samples) sum += x.toDouble() * x
    val db = 10 * Math.log10(maxOf(sum / samples.size / (32768.0 * 32768.0), 1e-10))
    val ms = samples.size * 1000L / SAMPLE_RATE
    lane.floorDb = if (lane.floorDb.isNaN() || db < lane.floorDb) db else lane.floorDb + FLOOR_RISE_DB_PER_S * ms / 1000.0
    val wasQuiet = lane.quietMs >= QUIET_MS
    if (db > lane.floorDb + GATE_DB) {
      if (wasQuiet) lane.reopened++
      lane.quietMs = 0
    } else {
      lane.quietMs += ms
    }
    return lane.quietMs >= QUIET_MS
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
    /** quiet gate: this long with nothing [GATE_DB] above the floor before the model is skipped */
    const val QUIET_MS = 3_000L
    const val GATE_DB = 4.0
    const val FLOOR_RISE_DB_PER_S = 1.0
    /** a model this slow leaves too little headroom on a warm phone */
    const val SLOW_MS_PER_S = 800L
    /** stats windows (~10 s of audio each) in a row before switching */
    const val SLOW_WINDOWS = 2
  }
}
