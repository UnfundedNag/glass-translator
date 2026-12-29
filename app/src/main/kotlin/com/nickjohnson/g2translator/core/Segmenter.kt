package com.nickjohnson.g2translator.core

/**
 * Where to cut a long utterance. 0.4.0 dinner test: in steady restaurant noise the voice detector never saw a pause,
 * one "utterance" grew to 48 s, every 2 s re-decode of it took longer (1 s -> 5 s) and Nick read the lens ~10 s late.
 * So utterances are cut at about [Segmenter.MAX_SEC] at the quietest moment of the last few seconds (most likely a
 * breath between words), finalized, and the rest carries on as the next utterance.
 */
object Segmenter {
  /** cut once an utterance reaches this length */
  const val MAX_SEC = 8f
  /** look for the quietest window within this many seconds before the limit */
  const val SEARCH_SEC = 3f

  /**
   * Index of the window to cut BEFORE (start of the quietest run of 3 windows) within [from, to), given per-window
   * loudness in dB. Ties go to the latest one, so the chunk is as long as allowed.
   */
  fun quietestCut(windowDb: List<Double>, from: Int, to: Int): Int {
    require(from in 0 until to && to <= windowDb.size)
    var best = to - 1
    var bestScore = Double.MAX_VALUE
    for (i in from until to) {
      // average over a small neighbourhood so one quiet window inside a word doesn't win over a real breath
      val lo = maxOf(0, i - 1)
      val hi = minOf(windowDb.size, i + 2)
      var sum = 0.0
      for (k in lo until hi) sum += windowDb[k]
      val score = sum / (hi - lo)
      if (score <= bestScore) { bestScore = score; best = i }
    }
    return best
  }
}
