package com.nickjohnson.g2translator.core.mt

import java.io.File
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.int
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import org.junit.AfterClass
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assume.assumeTrue
import org.junit.BeforeClass
import org.junit.Test

/**
 * Golden tests against the Python reference (/root/mt-ref/ref.py = sentencepiece + onnxruntime greedy decode).
 * Needs the real models: MT_MODELS (default /root/mt-models) and MT_GOLDEN (default tools/mt-ref/golden.json in this repo).
 * Skipped (not failed) where they are absent, e.g. a fresh clone without the models.
 */
class MtGoldenTest {
  companion object {
    private val models = File(System.getenv("MT_MODELS") ?: "/root/mt-models")
    private val goldenFile = File(System.getenv("MT_GOLDEN") ?: "../tools/mt-ref/golden.json")
    private var enPt: MarianTranslator? = null
    private var ptEn: MarianTranslator? = null

    @BeforeClass @JvmStatic fun load() {
      if (!goldenFile.exists() || !File(models, "en-romance/source.spm").exists()) return
      enPt = MarianTranslator(File(models, "en-romance"), ">>pt_br<<")
      ptEn = MarianTranslator(File(models, "romance-en"), null)
    }

    @AfterClass @JvmStatic fun close() {
      enPt?.close()
      ptEn?.close()
    }
  }

  private fun cases(dir: String) =
    Json.parseToJsonElement(goldenFile.readText()).jsonObject.getValue(dir).jsonArray.map { it.jsonObject }

  private fun ids(e: kotlinx.serialization.json.JsonObject, k: String) = e.getValue(k).jsonArray.map { it.jsonPrimitive.int }

  private fun check(dir: String, t: MarianTranslator) {
    for (c in cases(dir)) {
      val src = c.getValue("src").jsonPrimitive.content
      val encoded = t.encode(src).map { it.toInt() }
      assertEquals("tokenize: $src", ids(c, "src_ids"), encoded)
      val out = t.translateIds(t.encode(src))
      assertEquals("decode ids: $src", ids(c, "out_ids"), out)
      assertEquals("text: $src", c.getValue("text").jsonPrimitive.content, t.decode(out))
    }
  }

  @Test fun enToPtMatchesReference() {
    assumeTrue(enPt != null)
    check("en-romance", enPt!!)
  }

  @Test fun ptToEnMatchesReference() {
    assumeTrue(ptEn != null)
    check("romance-en", ptEn!!)
  }

  /**
   * 0.4.8 models (tools/mt-ref/ref.py): "Fast" = sped-up Opus-MT, must give the SAME ids as the original; "Better" =
   * tc-bible-big (16-head KV cache, own pad/eos ids). One model at a time: the big ones are ~350 MB each.
   */
  private fun checkDir(dir: String, tag: String?) {
    val d = File(models, dir)
    assumeTrue(goldenFile.exists() && File(d, "source.spm").exists())
    MarianTranslator(d, tag, threads = 2).use { check(dir, it) }
  }

  @Test fun fastEnPtMatchesReference() = checkDir("en-romance-fixed", ">>pt_br<<")
  @Test fun fastPtEnMatchesReference() = checkDir("romance-en-fixed", null)
  @Test fun betterEnPtMatchesReference() = checkDir("tcbible-5-itc", ">>por<<")
  @Test fun betterPtEnMatchesReference() = checkDir("tcbible-roa-en", null)

  /** tc-bible-big writes letters it has no piece for as UTF-8 byte pieces (Nick saw "<0xC3><0x94>" on the lens) */
  @Test fun bytePiecesBecomeLetters() {
    assertEquals("Ônibus às 8", SentencePiece.detokenize(listOf("▁", "<0xC3>", "<0x94>", "nibus", "▁às", "▁8")))
    assertEquals("Ç", SentencePiece.detokenize(listOf("▁", "<0xC3>", "<0x87>")))
    assertEquals("ok", SentencePiece.detokenize(listOf("▁ok")))
  }

  @Test fun dialogueDashIsRemoved() {
    assertEquals("É longe?", MarianTranslator.cleanOutput("- É longe?"))
    assertEquals("Boa noite.", MarianTranslator.cleanOutput("– Boa noite."))
    assertEquals("-5 graus", MarianTranslator.cleanOutput("-5 graus"))
  }

  @Test fun repeatGuard() {
    val loop = mutableListOf(5, 6, 7, 9, 7, 9, 7, 9, 7, 9)
    assertEquals(false, MarianTranslator.cutRepeat(loop.subList(0, 8).toMutableList()))
    assertEquals(true, MarianTranslator.cutRepeat(loop))
    assertEquals(listOf(5, 6, 7, 9), loop)
    val one = mutableListOf(1, 2, 2, 2, 2)
    assertEquals(true, MarianTranslator.cutRepeat(one))
    assertEquals(listOf(1, 2), one)
    assertEquals(false, MarianTranslator.cutRepeat(mutableListOf(1, 2, 2, 2)))
  }

  /** The reference dropped "Can you speak more slowly?" when given two sentences; translate() splits them. */
  @Test fun twoSentencesAreNotDropped() {
    assumeTrue(enPt != null)
    assertEquals(
      "Pode falar mais devagar? Ainda estou aprendendo português.",
      enPt!!.translate("Can you speak more slowly? I am still learning Portuguese."),
    )
  }

  @Test fun splitSentences() {
    assertEquals(listOf("Hi.", "How are you?", "Fine!"), MarianTranslator.splitSentences(" Hi. How are you?  Fine! "))
    assertEquals(listOf("3.5 km away"), MarianTranslator.splitSentences("3.5 km away"))
    assertEquals(emptyList<String>(), MarianTranslator.splitSentences("   "))
  }

  @Test fun langId() {
    assertEquals(LangId.Lang.EN, LangId.detect("Where is the nearest pharmacy?"))
    assertEquals(LangId.Lang.PT, LangId.detect("Onde fica a farmácia mais próxima?"))
    assertEquals(LangId.Lang.PT, LangId.detect("A gente vai na casa da minha sogra amanhã de manhã."))
    assertEquals(LangId.Lang.EN, LangId.detect("I would like a coffee with milk, please."))
    assertEquals(LangId.Lang.PT, LangId.detect("Você pode falar mais devagar?"))
    assertNull(LangId.detect("ok"))
  }
}
