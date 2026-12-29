package com.nickjohnson.g2translator.core

import com.nickjohnson.g2translator.core.mt.LangId
import com.nickjohnson.g2translator.core.mt.LangId.Lang

/** Who should read a translation. */
enum class Audience(val wire: String) { LENS("lens"), PHONE("phone"), BOTH("both") }

sealed interface Mode {
  /** One direction for any mic; results everywhere. */
  data class Single(val direction: Direction) : Mode

  /**
   * Face-to-face (Nick's feature request, ): the wearer speaks [mine] into the glasses mic and the other person
   * reads the translation on the PHONE; the other person speaks [theirs] into the phone mic and the wearer reads the
   * translation on the LENS.
   */
  data class Conversation(val mine: Lang = Lang.EN, val theirs: Lang = Lang.PT) : Mode {
    fun swapped() = Conversation(theirs, mine)
  }
}

data class Route(val from: Lang, val to: Lang, val audience: Audience)

/**
 * Conversation mode routing = LANGUAGE ONLY (Nick, 2026-12-21, after the lunch test: "Microphone location fails. Put
 * English on the glasses, Portuguese on the phone. Wherever it came from, put it in the right place.")
 * Heard [Mode.Conversation.theirs] (Portuguese) -> translated into mine -> LENS.
 * Heard [Mode.Conversation.mine] (English) -> translated into theirs -> PHONE.
 * The mic only breaks ties when the language can't be told (one or two words). Both mics hear every sentence; the
 * Pipeline drops the second copy by CONTENT (see [Dedupe]), not by which mic heard it.
 * (0.3.2 tried "louder mic = speaker"; it failed in the real test and was removed.)
 */
object Router {
  fun route(mode: Mode, source: Source, text: String): Route = when (mode) {
    is Mode.Single -> Route(mode.direction.fromLang, mode.direction.toLang, Audience.BOTH)
    is Mode.Conversation -> {
      val lang = LangId.detect(text) ?: if (source == Source.GLASSES_WS) mode.mine else mode.theirs
      forLang(mode, lang)
    }
  }

  fun forLang(mode: Mode.Conversation, lang: Lang): Route =
    if (lang == mode.theirs) Route(mode.theirs, mode.mine, Audience.LENS) else Route(mode.mine, mode.theirs, Audience.PHONE)
}

/**
 * Both mics transcribe the same sentence. A transcript is a duplicate if one from the OTHER mic, seen within
 * [windowMs], shares most of its words (overlap / shorter one's word count >= [minOverlap]).
 */
class Dedupe(private val windowMs: Long = 4000, private val minOverlap: Double = 0.6) {
  private data class Seen(val source: Source, val words: Set<String>, val atNs: Long)
  private val recent = ArrayDeque<Seen>()

  fun isDuplicate(source: Source, text: String, nowNs: Long): Boolean {
    while (recent.isNotEmpty() && nowNs - recent.first().atNs > windowMs * 1_000_000) recent.removeFirst()
    val words = words(text)
    val dup = words.isNotEmpty() && recent.any { s ->
      s.source != source && s.words.isNotEmpty() &&
        (s.words intersect words).size.toDouble() / minOf(s.words.size, words.size) >= minOverlap
    }
    if (!dup) recent.addLast(Seen(source, words, nowNs))
    return dup
  }

  private fun words(t: String) = t.lowercase().split(Regex("[^\\p{L}\\p{N}']+")).filter { it.isNotEmpty() }.toSet()
}

val Direction.fromLang get() = if (this == Direction.EN_PT) Lang.EN else Lang.PT
val Direction.toLang get() = if (this == Direction.EN_PT) Lang.PT else Lang.EN
val Lang.wire get() = if (this == Lang.EN) "en" else "pt-BR"

/** Translation backend (Opus-MT on the phone; a fake in tests). Called on the pipeline thread only. */
interface Translators {
  val name: String
  fun translate(from: Lang, to: Lang, text: String): String
  fun close() {}
}

/** Until a translation model is installed: says so instead of pretending. */
object NoTranslation : Translators {
  override val name = "none"
  override fun translate(from: Lang, to: Lang, text: String) = "(no translation model: download Opus-MT)"
}
