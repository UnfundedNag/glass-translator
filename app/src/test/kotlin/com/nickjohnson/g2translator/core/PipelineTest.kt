package com.nickjohnson.g2translator.core

import com.nickjohnson.g2translator.core.mt.LangId.Lang
import java.net.URI
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.LinkedBlockingQueue
import java.util.concurrent.TimeUnit
import kotlin.math.PI
import kotlin.math.sin
import org.java_websocket.client.WebSocketClient
import org.java_websocket.handshake.ServerHandshake
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class PipelineTest {
  private fun tone(ms: Int, amp: Double = 6000.0) =
    ShortArray(SAMPLE_RATE * ms / 1000) { i -> (amp * sin(2 * PI * 220 * i / SAMPLE_RATE)).toInt().toShort() }

  private fun silence(ms: Int) = ShortArray(SAMPLE_RATE * ms / 1000) { i -> (((i % 7) - 3) * 20).toShort() }

  private class Collect : EngineListener {
    val partials = mutableListOf<Pair<Source, String>>()
    val finals = mutableListOf<Triple<Source, String, Long>>()
    override fun onPartial(source: Source, id: Long, text: String) { partials += source to text }
    override fun onTranscript(source: Source, id: Long, text: String, eosNs: Long, textNs: Long, audioMs: Long, audio: FloatArray?) {
      finals += Triple(source, text, audioMs)
    }
  }

  /** Translates by tagging, so tests can see direction without a model. */
  private object TagTranslators : Translators {
    override val name = "tag"
    override fun translate(from: Lang, to: Lang, text: String) = "[${from.name}>${to.name}] $text"
  }

  @Test fun stubEngineCutsTwoUtterances() {
    val e = StubEngine().apply { configure(null) }
    val c = Collect()
    for (chunk in listOf(silence(500), tone(1200), silence(800), tone(700), silence(800))) {
      chunk.toList().chunked(800).forEach { e.accept(Source.PHONE_MIC, it.toShortArray(), c) }
    }
    assertEquals(2, c.finals.size)
    assertTrue(c.finals[0].second.contains("1.2 s"))
    assertEquals(1200L, c.finals[0].third)
    assertTrue(c.partials.isNotEmpty())
  }

  @Test fun stubEngineKeepsSourcesApart() {
    val e = StubEngine().apply { configure(null) }
    val c = Collect()
    // interleave: phone speaks while glasses is silent, then the reverse
    e.accept(Source.PHONE_MIC, silence(300) + tone(800) + silence(800), c)
    e.accept(Source.GLASSES_WS, silence(300) + tone(600) + silence(800), c)
    assertEquals(listOf(Source.PHONE_MIC, Source.GLASSES_WS), c.finals.map { it.first })
  }

  @Test fun shortBlipIsIgnored() {
    val e = StubEngine().apply { configure(null) }
    val c = Collect()
    e.accept(Source.PHONE_MIC, silence(300) + tone(100) + silence(900), c)
    assertEquals(0, c.finals.size)
  }

  @Test fun pcmDecodeIsLittleEndian() {
    val s = pcm16leToShorts(byteArrayOf(0x34, 0x12, 0xFF.toByte(), 0xFF.toByte()))
    assertEquals(0x1234.toShort(), s[0])
    assertEquals((-1).toShort(), s[1])
  }

  @Test fun routerSingleMode() {
    assertEquals(Route(Lang.PT, Lang.EN, Audience.BOTH), Router.route(Mode.Single(Direction.PT_EN), Source.PHONE_MIC, "anything"))
  }

  /** Nick's rule after the lunch test: English on the glasses, Portuguese on the phone, whichever mic heard it. */
  @Test fun routerConversationByLanguageOnly() {
    val m = Mode.Conversation(mine = Lang.EN, theirs = Lang.PT)
    for (src in Source.entries) {
      assertEquals(Route(Lang.PT, Lang.EN, Audience.LENS), Router.route(m, src, "Onde fica a estação?"))
      assertEquals(Route(Lang.EN, Lang.PT, Audience.PHONE), Router.route(m, src, "Where is the station?"))
    }
    // too short to tell: the mic breaks the tie
    assertEquals(Audience.PHONE, Router.route(m, Source.GLASSES_WS, "ok").audience)
    assertEquals(Audience.LENS, Router.route(m, Source.PHONE_MIC, "ok").audience)
    // swap: Portuguese on the glasses, English on the phone
    assertEquals(Route(Lang.EN, Lang.PT, Audience.LENS), Router.route(m.swapped(), Source.PHONE_MIC, "Where is the station?"))
  }

  @Test fun dedupeByContent() {
    val d = Dedupe(windowMs = 4000)
    val s = 1_000_000_000L
    assertFalse(d.isDuplicate(Source.PHONE_MIC, "Onde fica a estação de trem?", 0))
    // same sentence from the other mic, slightly different transcript -> duplicate
    assertTrue(d.isDuplicate(Source.GLASSES_WS, "onde fica estação de trem", 1 * s))
    // a partial copy (the other mic caught only the end) -> duplicate
    assertTrue(d.isDuplicate(Source.GLASSES_WS, "estação de trem", 2 * s))
    // a different sentence -> kept
    assertFalse(d.isDuplicate(Source.GLASSES_WS, "Where is the train station?", 2 * s))
    // the same mic repeating itself is not cross-talk
    assertFalse(d.isDuplicate(Source.PHONE_MIC, "Onde fica a estação de trem?", 3 * s))
    // outside the window -> kept
    assertFalse(d.isDuplicate(Source.GLASSES_WS, "Onde fica a estação de trem?", 9 * s))
  }

  /** Counts translator calls, to prove the per-sentence cache. */
  private class CountingTranslators : Translators {
    override val name = "count"
    val calls = mutableListOf<String>()
    override fun translate(from: Lang, to: Lang, text: String): String { calls += text; return "[${from.name}>${to.name}] $text" }
  }

  /** Each accept() replays the next step: "i:" interim, "f:" final. */
  private class StreamEngine(private val steps: List<Triple<Source, String, Long>>) : Engine {
    override val name = "stream"
    private var i = 0
    override fun configure(language: String?) {}
    override fun accept(source: Source, samples: ShortArray, listener: EngineListener) {
      val (s, t, id) = steps.getOrNull(i++) ?: return
      if (t.startsWith("i:")) listener.onPartialTranscript(s, id, t.removePrefix("i:"))
      else if (t.startsWith("c:")) listener.onPartialTranscript(s, id, t.removePrefix("c:"), continued = true)
      else listener.onTranscript(s, id, t.removePrefix("f:"), 0, 1_000_000, 1000)
    }
    override fun flush(source: Source?, listener: EngineListener) {}
  }

  /** Long talkers (Nick: "you don't start reading for 15+ seconds"): complete sentences are shown while they talk. */
  @Test fun streamingInterimsTranslateCompleteSentences() {
    val tr = CountingTranslators()
    val p = Pipeline(
      StreamEngine(
        listOf(
          Triple(Source.PHONE_MIC, "i:Onde fica a estação? E o", 1L),
          Triple(Source.GLASSES_WS, "i:Onde fica a estação? E o ônibus", 1L), // the other mic, same speech: ignored
          Triple(Source.PHONE_MIC, "i:Onde fica a estação? E o ônibus sai quando?", 1L),
          Triple(Source.PHONE_MIC, "f:Onde fica a estação? E o ônibus sai quando?", 1L),
        ),
      ),
      Mode.Conversation(Lang.EN, Lang.PT),
    )
    p.setTranslators({ tr })
    val partials = mutableListOf<PartialMessage>()
    val finals = mutableListOf<FinalMessage>()
    p.outputs = { if (it is PartialMessage) partials += it; if (it is FinalMessage) finals += it }
    p.accept(Source.PHONE_MIC, ShortArray(1)); p.drain()
    assertEquals("[PT>EN] Onde fica a estação? …", p.state.value.interims[Audience.LENS]?.translation)
    p.accept(Source.GLASSES_WS, ShortArray(1)); p.drain()
    assertEquals(Source.PHONE_MIC, p.state.value.interims[Audience.LENS]?.source)
    p.accept(Source.PHONE_MIC, ShortArray(1))
    p.accept(Source.PHONE_MIC, ShortArray(1)); p.drain()
    assertEquals(2, partials.count { it.translation != null })
    assertEquals("lens", partials.last().audience)
    assertEquals("[PT>EN] Onde fica a estação? [PT>EN] E o ônibus sai quando?", finals.single().translation)
    // each sentence went through the translator once, although it appeared in 2 interims + the final
    assertEquals(listOf("Onde fica a estação?", "E o ônibus sai quando?"), tr.calls)
    assertTrue("final clears the interim", p.state.value.interims.isEmpty())
    p.close()
  }

  /** 0.4.0 car log: interim language flipped en/pt between updates; now decided once (>= 4 words) per utterance. */
  @Test fun interimLanguageIsStickyPerUtterance() {
    val p = Pipeline(
      StreamEngine(
        listOf(
          Triple(Source.GLASSES_WS, "i:the uh", 1L), // too few words: no route yet, nothing shown
          Triple(Source.GLASSES_WS, "i:Where is the station? E", 1L), // decided: English -> phone
          Triple(Source.GLASSES_WS, "i:onde fica a estação e o ônibus", 1L), // noisy re-decode looks Portuguese: stays
        ),
      ),
      Mode.Conversation(Lang.EN, Lang.PT),
    )
    p.setTranslators({ TagTranslators })
    val partials = mutableListOf<PartialMessage>()
    p.outputs = { if (it is PartialMessage) partials += it }
    repeat(3) { p.accept(Source.GLASSES_WS, ShortArray(1)) }
    p.drain()
    assertEquals(listOf("phone", "phone"), partials.map { it.audience })
    p.close()
  }

  @Test fun streamingRunOnWithoutFullStopIsTranslatedWhole() {
    val longText = "e aí a gente foi na casa da minha sogra e depois passamos no mercado pra comprar"
    val p = Pipeline(StreamEngine(listOf(Triple(Source.PHONE_MIC, "i:$longText", 1L))), Mode.Conversation(Lang.EN, Lang.PT))
    p.setTranslators({ TagTranslators })
    p.accept(Source.PHONE_MIC, ShortArray(1)); p.drain()
    assertEquals("[PT>EN] $longText", p.state.value.interims[Audience.LENS]?.translation)
    p.close()
  }

  /** Engine that replays scripted transcripts, like a real engine: ids count from 1 per source. */
  private class ScriptedEngine(private val script: List<Triple<Source, String, Long>>) : Engine {
    override val name = "scripted"
    var fed = 0
    override fun configure(language: String?) {}
    override fun accept(source: Source, samples: ShortArray, listener: EngineListener) {
      if (fed < script.size) {
        val (s, text, id) = script[fed++]
        if (text.startsWith("partial")) listener.onPartial(s, id, text)
        else listener.onTranscript(s, id, text, 0, 1_000_000, 100)
      }
    }
    override fun flush(source: Source?, listener: EngineListener) {}
  }

  @Test fun conversationEndToEnd() {
    val engine = ScriptedEngine(
      listOf(
        Triple(Source.GLASSES_WS, "Where is the station?", 1L),
        Triple(Source.PHONE_MIC, "Where is the station?", 1L), // cross-talk copy
        Triple(Source.PHONE_MIC, "Onde fica a estação?", 2L),
      ),
    )
    val p = Pipeline(engine, Mode.Conversation(Lang.EN, Lang.PT))
    p.setTranslators({ TagTranslators })
    val finals = mutableListOf<FinalMessage>()
    p.outputs = { if (it is FinalMessage) finals += it }
    // both mics deliver audio, so both count as live
    p.accept(Source.GLASSES_WS, ShortArray(1))
    p.accept(Source.PHONE_MIC, ShortArray(1))
    p.accept(Source.PHONE_MIC, ShortArray(1))
    p.drain()
    assertEquals(2, finals.size)
    assertEquals("phone", finals[0].audience)
    assertEquals("[EN>PT] Where is the station?", finals[0].translation)
    assertEquals("lens", finals[1].audience)
    assertEquals("[PT>EN] Onde fica a estação?", finals[1].translation)
    assertEquals(1, p.state.value.droppedCrossTalk)
    assertEquals(setOf(Source.GLASSES_WS, Source.PHONE_MIC), p.state.value.liveSources)
    p.close()
  }

  /** Regression for the 0.2.0 CRASH_JAVA: repeated engine ids became duplicate LazyColumn keys. */
  @Test fun utteranceNumbersNeverRepeat() {
    // engine A: phone #1, glasses #1 (same engine id, other source), phone #2 twice (15 s force-cut)
    val p = Pipeline(
      ScriptedEngine(
        listOf(
          Triple(Source.PHONE_MIC, "partial", 1L), Triple(Source.PHONE_MIC, "one", 1L),
          Triple(Source.GLASSES_WS, "two", 1L),
          Triple(Source.PHONE_MIC, "three", 2L), Triple(Source.PHONE_MIC, "four", 2L),
        ),
      ),
    )
    repeat(5) { p.accept(Source.PHONE_MIC, ShortArray(1)) }
    // model switch: engine B counts from 1 again
    p.setEngine({ ScriptedEngine(listOf(Triple(Source.PHONE_MIC, "five", 1L))) })
    p.accept(Source.PHONE_MIC, ShortArray(1))
    p.drain()
    val ids = p.state.value.history.map { it.id }
    assertEquals(listOf(1L, 2L, 3L, 4L, 5L), ids)
    p.close()
  }

  @Test fun websocketRoundTrip() {
    val pipeline = Pipeline(StubEngine())
    val port = 18790
    val server = LocalWsServer(pipeline, port).apply { start() }
    Thread.sleep(300)
    val inbox = LinkedBlockingQueue<String>()
    val client = object : WebSocketClient(URI("ws://127.0.0.1:$port/")) {
      override fun onOpen(h: ServerHandshake) {}
      override fun onMessage(m: String) { inbox.put(m) }
      override fun onClose(code: Int, reason: String?, remote: Boolean) {}
      override fun onError(ex: Exception) { throw ex }
    }
    try {
      assertTrue(client.connectBlocking(3, TimeUnit.SECONDS))
      assertTrue(inbox.poll(3, TimeUnit.SECONDS)!!.contains("\"type\":\"status\""))
      client.send("""{"type":"direction","value":"pt-en"}""")
      assertTrue(inbox.poll(3, TimeUnit.SECONDS)!!.contains("\"direction\":\"pt-en\""))
      for (chunk in listOf(silence(300), tone(1000), silence(1000))) {
        val bb = ByteBuffer.allocate(chunk.size * 2).order(ByteOrder.LITTLE_ENDIAN)
        chunk.forEach { bb.putShort(it) }
        bb.array().toList().chunked(1600).forEach { client.send(it.toByteArray()) }
      }
      val msgs = mutableListOf<String>()
      while (msgs.none { it.contains("\"type\":\"final\"") }) msgs += inbox.poll(3, TimeUnit.SECONDS) ?: break
      val final = msgs.firstOrNull { it.contains("\"type\":\"final\"") }
      assertNotNull("no final; got $msgs", final)
      assertTrue(final!!.contains("\"from\":\"pt-BR\""))
      assertTrue(final.contains("\"source\":\"glasses\""))
      assertTrue(final.contains("\"audience\":\"both\""))
      assertTrue(final.contains("\"total_ms\""))
      assertTrue(msgs.any { it.contains("\"type\":\"partial\"") && it.contains("\"source\":\"glasses\"") })
      client.send("""{"type":"nonsense"}""")
      var err: String? = null
      repeat(5) { inbox.poll(2, TimeUnit.SECONDS)?.let { if (it.contains("\"type\":\"error\"")) err = it } }
      assertNotNull(err)
    } finally {
      client.closeBlocking()
      server.stop(500)
      pipeline.close()
    }
  }

  /** Regression for 0.3.0: stub output reached translation and the conversation lens panel. */
  @Test fun stubTranscriptsAreNeverTranslatedOrRouted() {
    val p = Pipeline(StubEngine(), Mode.Conversation(Lang.EN, Lang.PT))
    p.setTranslators({ TagTranslators })
    p.accept(Source.PHONE_MIC, silence(300) + tone(800) + silence(900))
    p.drain()
    val u = p.state.value.history.single()
    assertEquals(Audience.BOTH, u.audience)
    assertEquals("(no speech model loaded)", u.translation)
    p.close()
  }

  @Test fun serverOnlyListensOnLoopback() {
    val server = LocalWsServer(Pipeline(StubEngine()), 18791)
    assertEquals("127.0.0.1", server.address.address.hostAddress)
  }

  /** 0.4.3 restaurant log: a wrong early decision kept the live text off the lens; two clear contradictions move it. */
  @Test fun interimRouteSwitchesAfterTwoClearContradictions() {
    val p = Pipeline(
      StreamEngine(
        listOf(
          Triple(Source.GLASSES_WS, "i:Where is the station? E", 1L), // decided: English -> phone
          Triple(Source.GLASSES_WS, "i:onde fica a estação e o ônibus", 1L), // 1st contradiction: stays
          Triple(Source.GLASSES_WS, "i:onde fica a estação e o ônibus sai quando", 1L), // 2nd: moves to the lens
        ),
      ),
      Mode.Conversation(Lang.EN, Lang.PT),
    )
    p.setTranslators({ TagTranslators })
    val partials = mutableListOf<PartialMessage>()
    p.outputs = { if (it is PartialMessage) partials += it }
    repeat(3) { p.accept(Source.GLASSES_WS, ShortArray(1)) }
    p.drain()
    assertEquals(listOf("phone", "phone", "phone", "lens"), partials.map { it.audience })
    assertEquals("the phone's stale live text is cleared", "", partials[2].translation)
    assertNull(p.state.value.interims[Audience.PHONE])
    assertNotNull(p.state.value.interims[Audience.LENS])
    p.close()
  }

  /** The rest of a cut utterance (same speaker, still talking) keeps the screen of the piece before it. */
  @Test fun restOfCutUtteranceKeepsItsRoute() {
    val p = Pipeline(
      StreamEngine(
        listOf(
          Triple(Source.PHONE_MIC, "f:Onde fica a estação de trem que você falou?", 1L), // -> lens
          Triple(Source.PHONE_MIC, "c:the uh and so", 2L), // looks English, but it's the same speaker going on
        ),
      ),
      Mode.Conversation(Lang.EN, Lang.PT),
    )
    p.setTranslators({ TagTranslators })
    val partials = mutableListOf<PartialMessage>()
    p.outputs = { if (it is PartialMessage) partials += it }
    repeat(2) { p.accept(Source.PHONE_MIC, ShortArray(1)) }
    p.drain()
    assertEquals(listOf("lens"), partials.map { it.audience })
    p.close()
  }

  /** Run-on interims are translated again only after they grew, not on every 2 s re-decode. */
  @Test fun runOnInterimIsRetranslatedOnlyAfterGrowth() {
    val a = "e aí a gente foi na casa da minha sogra e depois passamos no mercado pra comprar"
    val b = "$a umas coisas"
    val c = "$b e depois voltamos pra casa bem tarde porque tinha"
    val tr = CountingTranslators()
    val p = Pipeline(
      StreamEngine(listOf(Triple(Source.PHONE_MIC, "i:$a", 1L), Triple(Source.PHONE_MIC, "i:$b", 1L), Triple(Source.PHONE_MIC, "i:$c", 1L))),
      Mode.Conversation(Lang.EN, Lang.PT),
    )
    p.setTranslators({ tr })
    repeat(3) { p.accept(Source.PHONE_MIC, ShortArray(1)) }
    p.drain()
    assertEquals(listOf(a, c), tr.calls)
    assertEquals("[PT>EN] $c", p.state.value.interims[Audience.LENS]?.translation)
    p.close()
  }

  /** Heat reaches the clients only when it crosses "hot" (moderate), not on every small change. */
  @Test fun hotPhoneIsReportedToClients() {
    val p = Pipeline(StreamEngine(emptyList()), Mode.Conversation(Lang.EN, Lang.PT))
    val statuses = mutableListOf<StatusMessage>()
    p.outputs = { if (it is StatusMessage) statuses += it }
    p.setThermal(1)
    p.setThermal(2)
    p.setThermal(3)
    p.setThermal(1)
    assertEquals(listOf(2, 1), statuses.map { it.thermal })
    p.close()
  }
}
