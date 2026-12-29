package com.nickjohnson.g2translator.core

import com.nickjohnson.g2translator.core.mt.LangId.Lang
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

/** Who is talking (0.4.7). A fake voice model: the audio's sample value IS the voice (k -> a direction in 8-D). */
class SpeakersTest {
  private object FakeVoices : VoiceEmbedder {
    override val name = "fake"
    override fun embed(samples: FloatArray): FloatArray {
      val k = Math.round(samples[0] * 10).toInt()
      // voice k: mostly axis k, a little shared component so different voices are not exactly orthogonal
      return FloatArray(8) { if (it == k) 1f else 0.1f }
    }
  }

  private fun voice(k: Int, sec: Float) = FloatArray((sec * SAMPLE_RATE).toInt()) { k / 10f }
  private fun vec(k: Int) = FakeVoices.embed(voice(k, 0.1f))

  @Test fun savedVoicesByNameOthersGetLetters() {
    val ana = VoiceProfile("Ana", vec(1))
    val t = SpeakerTracker(listOf(ana, VoiceProfile("Sam", vec(2), me = true)))
    assertEquals("Ana", t.identify(vec(1), 3f).label)
    val nick = t.identify(vec(2), 3f)
    assertEquals("Me", nick.label)
    assertTrue(nick.me)
    // a stranger: too short to start a voice -> unknown
    assertNull(t.identify(vec(3), 1.6f).label)
    assertEquals("A", t.identify(vec(3), 3f).label)
    assertEquals("A", t.identify(vec(3), 1.6f).label) // known now, even when short
    assertEquals("B", t.identify(vec(4), 4f).label)
    assertEquals(2, t.sessionVoices)
    t.resetSession()
    assertEquals("A", t.identify(vec(4), 4f).label)
  }

  @Test fun enrollmentAveragesPiecesAndSkipsShortOnes() {
    val e = Enrollment("Ana", me = false, source = Source.GLASSES_WS, targetSec = 10f)
    e.add(voice(1, 1.0f)) // too short: ignored
    assertEquals(0f, e.seconds)
    e.add(voice(1, 6f))
    assertFalse(e.done)
    e.add(voice(1, 5f))
    assertTrue(e.done)
    val p = e.finish(FakeVoices)
    assertEquals("Ana", p.name)
    assertTrue(cosine(normalize(vec(1)), p.vector) > 0.99f)
  }

  @Test fun noiseGuard() {
    assertTrue(NoiseGuard.isNoise("Hmm.", 800))
    assertTrue(NoiseGuard.isNoise("", 800))
    assertTrue("one word in 7 s of 'speech' = noise", NoiseGuard.isNoise("Obrigado.", 7000))
    assertFalse("a short real answer", NoiseGuard.isNoise("Sim.", 1200))
    assertFalse(NoiseGuard.isNoise("É.", 900))
    assertFalse(NoiseGuard.isNoise("A gente foi no mercado ontem à tarde.", 4000))
    assertTrue(NoiseGuard.onlyFillers("uh hum"))
    assertFalse(NoiseGuard.onlyFillers("the uh"))
  }

  /** Steps: (source, "i:"/"f:" text, engine id, voice k, seconds of audio). */
  private class VoiceEngine(private val steps: List<Step>) : Engine {
    data class Step(val source: Source, val text: String, val id: Long, val k: Int, val sec: Float)
    override val name = "voice-stream"
    private var i = 0
    override fun configure(language: String?) {}
    override fun accept(source: Source, samples: ShortArray, listener: EngineListener) {
      val s = steps.getOrNull(i++) ?: return
      val audio = FloatArray((s.sec * SAMPLE_RATE).toInt()) { s.k / 10f }
      val ms = (s.sec * 1000).toLong()
      if (s.text.startsWith("i:")) listener.onPartialTranscript(s.source, s.id, s.text.removePrefix("i:"), audio = audio)
      else listener.onTranscript(s.source, s.id, s.text.removePrefix("f:"), 0, 1_000_000, ms, audio)
    }
    override fun flush(source: Source?, listener: EngineListener) {}
  }

  private object Tag : Translators {
    override val name = "tag"
    override fun translate(from: Lang, to: Lang, text: String) = "[${from.name}>${to.name}] $text"
  }

  private fun pipeline(mode: Mode, vararg steps: VoiceEngine.Step): Pipeline {
    val p = Pipeline(VoiceEngine(steps.toList()), mode)
    p.setTranslators({ Tag })
    p.setVoiceModel("fake") { FakeVoices }
    p.setVoices(listOf(VoiceProfile("Ana", vec(1)), VoiceProfile("Sam", vec(2), me = true)))
    return p
  }

  private fun Pipeline.feed(n: Int) { repeat(n) { accept(Source.GLASSES_WS, ShortArray(1)) }; drain() }

  /** pick out one person in a crowd: with "only Ana", everyone else stays off the lens. */
  @Test fun focusKeepsOtherVoicesOffTheLens() {
    val p = pipeline(
      Mode.Single(Direction.PT_EN),
      VoiceEngine.Step(Source.GLASSES_WS, "i:A gente vai pedir a sobremesa agora?", 1, k = 3, sec = 2f), // stranger
      VoiceEngine.Step(Source.GLASSES_WS, "f:A gente vai pedir a sobremesa agora?", 1, k = 3, sec = 3f),
      VoiceEngine.Step(Source.GLASSES_WS, "i:Eu quero o pudim.", 2, k = 1, sec = 2f), // Ana
      VoiceEngine.Step(Source.GLASSES_WS, "f:Eu quero o pudim.", 2, k = 1, sec = 2.5f),
    )
    p.setFocus("Ana")
    val out = mutableListOf<ServerMessage>()
    p.outputs = { out += it }
    p.feed(4)
    val finals = out.filterIsInstance<FinalMessage>()
    assertEquals(listOf("Eu quero o pudim."), finals.map { it.text })
    assertEquals("Ana", finals.single().speaker)
    assertTrue(out.filterIsInstance<PartialMessage>().none { it.text.contains("sobremesa") })
    assertEquals(1, p.state.value.hiddenByFocus)
    assertEquals("both screens of the app still list everything", 2, p.state.value.history.size)
    p.close()
  }

  /** Conversation mode: the wearer's saved voice goes to the phone, Ana's to the lens, whatever the language. */
  @Test fun conversationRoutesByVoice() {
    val p = pipeline(
      Mode.Conversation(Lang.EN, Lang.PT),
      VoiceEngine.Step(Source.GLASSES_WS, "f:Obrigado, tá ótimo.", 1, k = 2, sec = 2f), // the wearer trying Portuguese
      VoiceEngine.Step(Source.GLASSES_WS, "f:Did you like it?", 2, k = 1, sec = 2f), // Ana in English
      VoiceEngine.Step(Source.GLASSES_WS, "f:Onde fica o banheiro?", 3, k = 5, sec = 3f), // stranger: language rule
    )
    val finals = mutableListOf<FinalMessage>()
    p.outputs = { if (it is FinalMessage) finals += it }
    p.feed(3)
    assertEquals(listOf("phone", "lens", "lens"), finals.map { it.audience })
    assertEquals("Obrigado, tá ótimo.", finals[0].translation) // pt for the phone: shown as is
    assertEquals("Did you like it?", finals[1].translation) // en for the lens: shown as is
    assertEquals(listOf("Me", "Ana", null), finals.map { it.speaker }) // one stranger: no letter needed yet
    p.close()
  }

  @Test fun noiseTranscriptIsDroppedAndClearsTheLiveLine() {
    val p = pipeline(
      Mode.Single(Direction.PT_EN),
      VoiceEngine.Step(Source.GLASSES_WS, "i:Obrigado tá", 1, k = 1, sec = 2f),
      VoiceEngine.Step(Source.GLASSES_WS, "f:Obrigado.", 1, k = 1, sec = 7f),
    )
    val out = mutableListOf<ServerMessage>()
    p.outputs = { out += it }
    p.feed(2)
    assertTrue(out.none { it is FinalMessage })
    val last = out.last() as PartialMessage
    assertEquals("", last.text)
    assertEquals(1, p.state.value.droppedAsNoise)
    p.close()
  }

  @Test fun recordingAVoiceSavesIt() {
    val p = pipeline(
      Mode.Single(Direction.PT_EN),
      VoiceEngine.Step(Source.GLASSES_WS, "f:Era uma vez uma menina que morava perto do mar.", 1, k = 6, sec = 8f),
      VoiceEngine.Step(Source.GLASSES_WS, "f:Todo dia ela ia até a praia ver os barcos chegando.", 2, k = 6, sec = 8f),
    )
    var saved: VoiceProfile? = null
    p.onEnrolled = { saved = it }
    p.startEnrollment("Ana", me = false, source = Source.GLASSES_WS, targetSec = 15f)
    p.feed(2)
    assertEquals("Ana", saved?.name)
    assertTrue(cosine(normalize(vec(6)), saved!!.vector) > 0.99f)
    assertNull(p.state.value.enrolling)
    p.close()
  }
}
