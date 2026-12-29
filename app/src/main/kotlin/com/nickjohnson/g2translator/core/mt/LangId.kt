package com.nickjohnson.g2translator.core.mt

/**
 * English vs Portuguese for conversation mode: the transcript's language, not the mic, decides the
 * translation direction. Function words + Portuguese-only letters are very reliable on full sentences; on one or two
 * words it may be unsure, and the caller falls back to the mic's "home" language.
 */
object LangId {
  enum class Lang { EN, PT }

  private val en = setOf(
    "the", "a", "an", "and", "or", "is", "are", "was", "were", "be", "to", "of", "in", "on", "at", "for", "with",
    "it", "this", "that", "i", "you", "he", "she", "we", "they", "my", "your", "do", "does", "did", "not", "what",
    "where", "when", "how", "why", "can", "could", "would", "will", "have", "has", "please", "thank", "thanks", "yes",
    "hello", "hi", "there", "here", "from", "but", "if", "so", "just", "very", "me", "our", "their", "it's", "i'm",
    "don't", "let's", "like", "want", "need", "go", "going",
  )
  private val pt = setOf(
    "o", "os", "as", "um", "uma", "e", "é", "de", "do", "da", "dos", "das", "em", "no", "na", "nos", "nas", "por",
    "para", "pra", "com", "não", "sim", "eu", "você", "vocês", "ele", "ela", "nós", "eles", "elas", "meu", "minha",
    "seu", "sua", "que", "qual", "onde", "quando", "como", "porque", "por que", "mas", "se", "muito", "obrigado",
    "obrigada", "olá", "oi", "tudo", "bem", "está", "estou", "são", "foi", "vai", "vou", "tem", "ter", "isso", "isto",
    "aqui", "ali", "gente", "também", "mais", "já", "ainda", "favor", "bom", "boa",
  )
  private val ptLetters = Regex("[ãõçâêôáéíóúà]")

  /** Returns the language, or null when the evidence is too thin to say. */
  fun detect(text: String): Lang? {
    val words = text.lowercase().split(Regex("[^\\p{L}']+")).filter { it.isNotEmpty() }
    if (words.isEmpty()) return null
    var e = words.count { it in en }.toDouble()
    var p = words.count { it in pt }.toDouble()
    p += ptLetters.findAll(text.lowercase()).count() * 0.7
    // "a", "e", "o", "no" exist in both lists' languages; weigh them less
    val shared = words.count { it == "a" || it == "no" }
    e -= shared * 0.5
    p -= shared * 0.5
    if (e <= 0.0 && p <= 0.0) return null
    return when {
      p > e * 1.3 -> Lang.PT
      e > p * 1.3 -> Lang.EN
      else -> null
    }
  }
}
