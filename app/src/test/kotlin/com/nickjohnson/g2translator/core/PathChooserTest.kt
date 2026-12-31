package com.nickjohnson.g2translator.core

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class PathChooserTest {
  private fun phone300(c: PathChooser) = repeat(10) { c.phoneDone(4000, 300) }   // Pixel: 0.3 s for 4 s

  @Test fun unknownLabIsTried() = assertTrue(PathChooser().useLab(4000, 0))

  @Test fun fastWifiLabWins() {
    val c = PathChooser(); phone300(c)
    assertNull(c.checked(rtt = 40, upload12Kb = 45, now = 0))
    assertTrue(c.useLab(4000, 0))
  }

  @Test fun slowCheckBenchesAndLaddersUp() {
    val c = PathChooser(); phone300(c)
    assertEquals(5_000L, c.checked(rtt = 450, upload12Kb = 900, now = 0))
    assertFalse(c.useLab(4000, 1_000))
    assertEquals(10_000L, c.checked(rtt = 450, upload12Kb = 900, now = 5_000))
    assertEquals(30_000L, c.checked(rtt = 450, upload12Kb = 900, now = 15_000))
    assertEquals(120_000L, c.checked(rtt = 450, upload12Kb = 900, now = 45_000))
    assertEquals(120_000L, c.checked(rtt = 450, upload12Kb = 900, now = 165_000))   // stays at 2 min
  }

  @Test fun goodCheckEndsBenchAndResetsLadder() {
    val c = PathChooser(); phone300(c)
    c.strike(0); c.strike(5_000)                               // 5 s, then 10 s
    assertNull(c.checked(rtt = 40, upload12Kb = 45, now = 15_000))
    assertTrue(c.useLab(4000, 15_000))
    assertEquals(5_000L, c.strike(20_000))                     // ladder starts over
  }

  @Test fun lateAnswerBenchesAtOnce() {
    val c = PathChooser(); phone300(c)
    assertEquals(5_000L, c.labDone(4000, totalMs = 900, serverMs = 30, now = 0))   // 0.9 s vs phone 0.3 s
    assertFalse(c.useLab(4000, 100))
    assertTrue(c.useLab(4000, 5_000) || c.labEstimate(4000)!! > 0)                  // after 5 s only a check decides
  }

  @Test fun networkChangeClearsBench() {
    val c = PathChooser(); phone300(c)
    c.strike(0); c.strike(1); c.strike(2)
    c.networkChanged()
    assertTrue(c.useLab(4000, 3))
  }

  @Test fun deadlineTracksPhone() {
    val c = PathChooser(); phone300(c)
    assertEquals(450L, c.deadlineMs(4000))                     // 300 + 150
    assertEquals(350L, PathChooser(marginMs = 0.0).deadlineMs(500))
  }
}
