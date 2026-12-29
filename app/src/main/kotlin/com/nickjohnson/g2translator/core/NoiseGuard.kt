package com.nickjohnson.g2translator.core

/**
 * Drops transcripts that are almost certainly the speech model "hearing" noise (0.4.6 restaurant: with the voice
 * detector calling everything speech, Parakeet turned cleaned-up background noise into stray words while nobody
 * talked). Only clear cases: nothing but filler sounds, or a long stretch of "speech" with hardly any words in it.
 */
object NoiseGuard {
  /** sounds, not words ("é" is NOT here: in Portuguese it is a real answer) */
  private val fillers = setOf("ah", "ahh", "eh", "uh", "um", "umm", "hum", "hm", "hmm", "mm", "mmm", "mhm", "oh", "ahn", "hã", "ã", "uhum")

  /** at least this long, and fewer words per second than [MIN_WORDS_PER_SEC] = noise (people say >= 1.5 words/s) */
  const val LONG_MS = 3000L
  const val MIN_WORDS_PER_SEC = 0.35

  fun words(text: String) = text.lowercase().split(Regex("[^\\p{L}\\p{N}']+")).filter { it.isNotEmpty() }

  fun onlyFillers(text: String) = words(text).let { w -> w.isEmpty() || w.all { it in fillers } }

  fun isNoise(text: String, audioMs: Long): Boolean {
    val w = words(text)
    if (w.isEmpty() || w.all { it in fillers }) return true
    return audioMs >= LONG_MS && w.size * 1000.0 / audioMs < MIN_WORDS_PER_SEC
  }
}
