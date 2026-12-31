package com.nickjohnson.g2translator.core

/** Speech recognition done somewhere other than the phone (the lab's GPU): text, or null = decode on the phone. */
interface RemoteStt {
  fun transcribe(samples: FloatArray, audioMs: Long): RemoteResult?
  /** a phone decode took [ms] for [audioMs] of audio (keeps the phone's estimate current) */
  fun phoneDone(audioMs: Long, ms: Long) {}
}

data class RemoteResult(val text: String, val totalMs: Long, val serverMs: Long)

/**
 * Per utterance: phone or lab, whichever answers sooner, with a [marginMs] head start for the lab because it saves the
 * phone's battery. Not "battery at any cost": a lab that would be slower by more than the margin is not used.
 *
 * Phone estimate = fixed + ms per second of audio, learned from its own decodes (starts at the Pixel 10's ~60 ms/s).
 * Lab estimate = network round trip + upload (16-bit PCM, 32 KB per second of audio) + server time, learned from real
 * lab decodes (no background traffic while the lab is doing well) and from retry checks.
 *
 * Lazy retry (0.6.1): a slow, late or failed lab answer BENCHES the lab: phone only, and one small check (a ping and a
 * 12 KB upload, never speech) after 5 s, then 10, 30, then every 120 s while it stays slow. A good check or a network
 * change ends the bench at once. Every lab request has a [deadlineMs]: phone estimate + margin. Past it the lab answer
 * is dropped and the phone decodes, so one bad moment on the network costs one sentence, not a backlog.
 */
class PathChooser(private val marginMs: Double = 150.0) {
  companion object {
    val LADDER_SEC = longArrayOf(5, 10, 30, 120)
    const val CHECK_AUDIO_MS = 4000L   // "would a typical 4 s sentence be fast enough?"
  }

  private var phoneFixedMs = 60.0
  private var phonePerSecMs = 60.0
  @Volatile var rttMs: Double? = null
    private set
  @Volatile var uploadMsPerKb = 0.3
    private set
  private var serverMs = 40.0
  private var step = -1
  @Volatile var benchedUntil = 0L
    private set

  fun phoneEstimate(audioMs: Long) = phoneFixedMs + phonePerSecMs * audioMs / 1000.0

  fun labEstimate(audioMs: Long): Double? = rttMs?.let { it + serverMs + uploadMsPerKb * kb(audioMs) }

  /** the lab must answer within this or the phone decodes instead (never below 350 ms: a round trip needs time) */
  fun deadlineMs(audioMs: Long): Long = maxOf(350.0, phoneEstimate(audioMs) + marginMs).toLong()

  fun benched(now: Long) = now < benchedUntil

  @Synchronized fun useLab(audioMs: Long, now: Long): Boolean {
    if (benched(now)) return false
    val lab = labEstimate(audioMs) ?: return true            // unknown (new network): try; the deadline protects us
    return lab <= phoneEstimate(audioMs) + marginMs
  }

  @Synchronized fun phoneDone(audioMs: Long, ms: Long) {
    if (audioMs < 500) return
    phonePerSecMs = ewma(phonePerSecMs, maxOf(0.0, ms - phoneFixedMs) * 1000.0 / audioMs)
  }

  /** a lab answer arrived in time. Returns the retry delay (ms) if it was still too slow to keep using, else null. */
  @Synchronized fun labDone(audioMs: Long, totalMs: Long, serverMs: Long, now: Long): Long? {
    this.serverMs = ewma(this.serverMs, serverMs.toDouble())
    val net = maxOf(1.0, totalMs - serverMs - uploadMsPerKb * kb(audioMs))
    rttMs = rttMs?.let { ewma(it, net) } ?: net
    return if (totalMs > phoneEstimate(audioMs) + marginMs) strike(now) else { step = -1; null }
  }

  /** the lab timed out or failed: bench it. Returns the delay (ms) until the retry check. */
  @Synchronized fun strike(now: Long): Long {
    step = minOf(step + 1, LADDER_SEC.size - 1)
    val delay = LADDER_SEC[step] * 1000
    benchedUntil = now + delay
    return delay
  }

  /**
   * Result of a retry check: [rtt] round trip, [upload12Kb] = one 12 KB POST (round trip included).
   * Returns null if the lab is good again (bench over), else the delay (ms) until the next check.
   */
  @Synchronized fun checked(rtt: Long, upload12Kb: Long, now: Long): Long? {
    rttMs = rtt.toDouble()                                    // a check replaces the estimate: the network moved on
    uploadMsPerKb = maxOf(0L, upload12Kb - rtt) / 12.0
    return if (labEstimate(CHECK_AUDIO_MS)!! <= phoneEstimate(CHECK_AUDIO_MS) + marginMs) {
      step = -1; benchedUntil = 0; null
    } else strike(now)
  }

  /** new network: forget it all and start over (the caller checks at once) */
  @Synchronized fun networkChanged() { rttMs = null; step = -1; benchedUntil = 0 }

  private fun kb(audioMs: Long) = audioMs * 32.0 / 1000.0
  private fun ewma(old: Double, new: Double) = old + 0.3 * (new - old)
}
