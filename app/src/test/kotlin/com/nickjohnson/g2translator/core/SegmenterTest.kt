package com.nickjohnson.g2translator.core

import org.junit.Assert.assertEquals
import org.junit.Test

class SegmenterTest {
  @Test fun cutsAtTheBreathNotInsideAWord() {
    // loud speech (-20 dB) with a 3-window breath (-45 dB) at 10..12 and a single quiet blip (-50 dB) at 4
    val db = MutableList(20) { -20.0 }
    db[4] = -50.0
    for (i in 10..12) db[i] = -45.0
    assertEquals(11, Segmenter.quietestCut(db, 2, 20))
  }

  @Test fun onlySearchesTheGivenRange() {
    val db = MutableList(20) { -20.0 }
    for (i in 2..4) db[i] = -60.0 // quieter, but outside the range
    for (i in 14..16) db[i] = -40.0
    assertEquals(15, Segmenter.quietestCut(db, 8, 20))
  }

  @Test fun noPauseAtAllCutsAtTheEnd() {
    val db = List(20) { -20.0 }
    assertEquals(19, Segmenter.quietestCut(db, 5, 20))
  }
}
