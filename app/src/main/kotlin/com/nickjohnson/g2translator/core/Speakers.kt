package com.nickjohnson.g2translator.core

import kotlin.math.sqrt

/**
 * Who is talking (0.4.7, pick out one person in a crowd). A voice model turns a stretch of speech into a
 * "voiceprint" (a vector; same voice = vectors point the same way). Saved voices ([VoiceProfile], recorded once in the
 * app) are recognised by name; anyone else gets a session letter (A, B, C ...), like Otter does live.
 * Voiceprints stay on the phone (app-private storage) and never go into logs or the diagnostics report.
 */
interface VoiceEmbedder {
  val name: String
  /** 16 kHz mono float samples -> embedding (any length; callers keep it >= [SpeakerTracker.MIN_SEC]) */
  fun embed(samples: FloatArray): FloatArray
  fun close() {}
}

/** A saved voice. [me] = the wearer (conversation mode sends their words to the phone for the other person). */
data class VoiceProfile(val name: String, val vector: FloatArray, val me: Boolean = false, val seconds: Float = 0f) {
  override fun equals(other: Any?) = other is VoiceProfile && other.name == name && other.me == me && other.vector.contentEquals(vector)
  override fun hashCode() = name.hashCode()
}

/**
 * Result for one utterance. [label] is what the lens shows ("Ana", "Me", "A"), null = not sure who (too short, or a
 * new voice heard only briefly). [profile] is set for saved voices. [score] = cosine similarity to the match.
 */
data class SpeakerMatch(val label: String?, val profile: VoiceProfile?, val score: Float) {
  val me get() = profile?.me == true
  /** log-safe description: never the saved name */
  fun logLabel(profiles: List<VoiceProfile>) = when {
    profile == null -> label ?: "unknown"
    profile.me -> "me"
    else -> "voice${profiles.indexOf(profile) + 1}"
  }
}

fun normalize(v: FloatArray): FloatArray {
  var s = 0.0
  for (x in v) s += x * x
  val n = sqrt(s).toFloat().takeIf { it > 1e-9f } ?: return v.copyOf()
  return FloatArray(v.size) { v[it] / n }
}

fun cosine(a: FloatArray, b: FloatArray): Float {
  var s = 0f
  for (i in a.indices) s += a[i] * b[i]
  return s
}

/** Mean of normalised embeddings, normalised: the voiceprint of a speaker from several pieces of their speech. */
fun meanVoice(parts: List<FloatArray>): FloatArray {
  require(parts.isNotEmpty())
  val acc = FloatArray(parts[0].size)
  for (p in parts) normalize(p).forEachIndexed { i, x -> acc[i] += x }
  return normalize(acc)
}

/**
 * Matches utterances to saved voices first, then to voices heard earlier this session; a long enough utterance that
 * matches nobody starts a new letter. Saved voices are never changed by what is heard (a misheard sentence must not
 * drift them); session voices are a running mean of their utterances. Pipeline thread only.
 */
class SpeakerTracker(
  profiles: List<VoiceProfile> = emptyList(),
  /** cosine similarity needed to say "same voice" (calibrated offline, tools/speaker-eval) */
  private val threshold: Float = DEFAULT_THRESHOLD,
) {
  var profiles: List<VoiceProfile> = profiles.map { it.copy(vector = normalize(it.vector)) }
    private set

  private class Session(val label: String, var centroid: FloatArray, var n: Int)
  private val session = ArrayList<Session>()
  private var nextLetter = 0

  /** voices with a letter this session */
  val sessionVoices get() = session.size

  fun setProfiles(p: List<VoiceProfile>) { profiles = p.map { it.copy(vector = normalize(it.vector)) } }

  /** forget the session letters (new conversation) */
  fun resetSession() { session.clear(); nextLetter = 0 }

  fun identify(embedding: FloatArray, seconds: Float): SpeakerMatch {
    val e = normalize(embedding)
    val best = profiles.maxByOrNull { cosine(e, it.vector) }
    val bestScore = best?.let { cosine(e, it.vector) } ?: -1f
    if (best != null && bestScore >= threshold) return SpeakerMatch(if (best.me) "Me" else best.name, best, bestScore)
    val s = session.maxByOrNull { cosine(e, it.centroid) }
    val sScore = s?.let { cosine(e, it.centroid) } ?: -1f
    if (s != null && sScore >= threshold) {
      if (seconds >= NEW_VOICE_SEC) {
        s.centroid = normalize(FloatArray(e.size) { s.centroid[it] * s.n + e[it] }.also { s.n++ })
      }
      return SpeakerMatch(s.label, null, sScore)
    }
    // nobody: only a solid stretch of speech starts a new voice (short bits give noisy voiceprints)
    if (seconds < NEW_VOICE_SEC || session.size >= MAX_SESSION_VOICES) return SpeakerMatch(null, null, maxOf(bestScore, sScore))
    val label = ('A' + nextLetter++ % 26).toString()
    session += Session(label, e, 1)
    return SpeakerMatch(label, null, maxOf(bestScore, sScore))
  }

  companion object {
    /**
     * tools/speaker-eval on Portuguese speech (MLS, 10 speakers), CAM++: same-voice scores average 0.62-0.81 clean and
     * 0.41-0.56 in babble at 5 dB SNR; different voices 0.09-0.20. Equal-error thresholds were 0.36-0.48 clean and
     * 0.20-0.28 noisy. 0.30 favours "not sure" over naming the wrong person; tune from the "speaker ... score" log lines.
     */
    const val DEFAULT_THRESHOLD = 0.30f
    /** shortest speech worth a voiceprint at all */
    const val MIN_SEC = 1.5f
    /** shortest speech that may start a new session voice or update one */
    const val NEW_VOICE_SEC = 2.5f
    const val MAX_SESSION_VOICES = 8
  }
}

/**
 * Recording a voice: collects the speech heard on one mic until [targetSec] of it, then averages voiceprints of
 * ~4 s pieces. Pieces shorter than [SpeakerTracker.MIN_SEC] are skipped.
 */
class Enrollment(val name: String, val me: Boolean, val source: Source, val targetSec: Float = 15f) {
  private val pieces = ArrayList<FloatArray>()
  var seconds = 0f
    private set
  val done get() = seconds >= targetSec

  fun add(audio: FloatArray) {
    if (audio.size < SpeakerTracker.MIN_SEC * SAMPLE_RATE) return
    pieces += audio
    seconds += audio.size.toFloat() / SAMPLE_RATE
  }

  fun finish(embedder: VoiceEmbedder): VoiceProfile {
    val step = 4 * SAMPLE_RATE
    val vs = ArrayList<FloatArray>()
    for (p in pieces) {
      var o = 0
      while (o < p.size) {
        val end = minOf(p.size, o + step)
        // a short tail joins the previous chunk instead of becoming a weak voiceprint
        if (p.size - end < SpeakerTracker.MIN_SEC * SAMPLE_RATE) { vs += embedder.embed(p.copyOfRange(o, p.size)); break }
        vs += embedder.embed(p.copyOfRange(o, end))
        o = end
      }
    }
    return VoiceProfile(name, meanVoice(vs), me, seconds)
  }
}
