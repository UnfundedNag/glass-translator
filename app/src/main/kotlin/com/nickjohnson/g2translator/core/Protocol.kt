package com.nickjohnson.g2translator.core

import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable
import kotlinx.serialization.json.Json

/** Loopback port the Hub app connects to (ws://127.0.0.1:PORT/). Not 8765: that was the probe server. */
const val PORT = 8790

/** Audio format everywhere in the pipeline: what the G2 glasses mic delivers. */
const val SAMPLE_RATE = 16_000

enum class Direction(val wire: String, val from: String, val to: String) {
  EN_PT("en-pt", "en", "pt-BR"),
  PT_EN("pt-en", "pt-BR", "en");

  companion object {
    fun fromWire(s: String): Direction? = entries.firstOrNull { it.wire == s }
  }
}

/** Where audio comes from. Sources run concurrently (conversation mode); each has its own voice-activity state. */
enum class Source(val wire: String) { PHONE_MIC("phone"), GLASSES_WS("glasses") }

/**
 * WebSocket protocol (all text frames are JSON; binary frames are raw PCM s16le mono 16 kHz).
 *
 * Client -> app:
 *   {"type":"hello","client":"g2-hub","version":1}       optional, first
 *   {"type":"direction","value":"en-pt"|"pt-en"}          switch translation direction
 *   <binary PCM>                                          audio, any frame size (glasses send 1600 bytes / 50 ms)
 *   {"type":"flush"}                                      end of speech now (e.g. user tapped), finalize the utterance
 *   {"type":"mic","value":"on"|"failed"|"off","frames":N} client's own mic state (so the app can show it)
 *
 * App -> client:
 *   {"type":"status", ...}                                on connect and whenever direction/engine/heat changes
 *      ("thermal": phone's Android thermal status; >= 2 = hot, the lens may show a "phone hot" marker)
 *   {"type":"partial","id":N,"text":"...","source":"phone"|"glasses"}     in-progress utterance N ("… listening")
 *   {"type":"partial",...,"translation":"...","audience":"lens"|"phone"|"both"} streaming: interim transcript +
 *      translation of its complete sentences, every ~2 s while someone talks; replaced by the final
 *   {"type":"final","id":N,"text":"...","translation":"...","timing":{...},
 *    "source":"phone"|"glasses","from":"en","to":"pt-BR","audience":"lens"|"phone"|"both"}
 *      audience: who should READ it. Conversation mode: the other person's words (phone mic) -> "lens";
 *      the wearer's words (glasses mic) -> "phone". Single mode: "both".
 *   partial/final "speaker": who is talking (saved voice name, "Me", or a session letter A/B/...), 0.4.7. When the
 *      user picks "lens shows only <name>", other speakers' lines are not sent to clients at all; a partial with
 *      empty text + translation clears the live line of that audience.
 *   {"type":"error","message":"..."}
 */
@Serializable
data class ClientMessage(
  val type: String,
  val value: String? = null,
  val client: String? = null,
  val version: Int? = null,
  /** "mic" messages: frames the client sent since its last report */
  val frames: Int? = null,
)

@Serializable
data class Timing(
  /** end of speech (VAD) -> final transcript ready */
  @SerialName("eos_to_text_ms") val eosToTextMs: Long,
  /** final transcript -> translation ready */
  @SerialName("text_to_mt_ms") val textToMtMs: Long,
  /** end of speech -> translation ready (the number the user feels) */
  @SerialName("total_ms") val totalMs: Long,
  /** length of the utterance's audio */
  @SerialName("audio_ms") val audioMs: Long,
)

@Serializable
sealed interface ServerMessage

@Serializable
@SerialName("status")
data class StatusMessage(
  val direction: String,
  val engine: String,
  val source: String?,
  val clients: Int,
  val version: Int = 2,
  val mode: String = "single",
  val mine: String? = null,
  val theirs: String? = null,
  val translator: String? = null,
  /** lens shows the original under each translation */
  val lensOriginal: Boolean = false,
  /** Android thermal status of the phone (0 none .. 6 shutdown); >= 2 = hot, live text is reduced to keep up */
  val thermal: Int = 0,
) : ServerMessage

@Serializable
@SerialName("partial")
data class PartialMessage(
  val id: Long,
  val text: String,
  val source: String? = null,
  /** streaming: translation of the complete sentences so far ("" until there is one) */
  val translation: String? = null,
  val audience: String? = null,
  /** 0.4.7: who is talking ("Ana", "Me", "A"...), null = unknown or speaker labels off */
  val speaker: String? = null,
) : ServerMessage

@Serializable
@SerialName("final")
data class FinalMessage(
  val id: Long,
  val text: String,
  val translation: String,
  val timing: Timing,
  val source: String? = null,
  val from: String? = null,
  val to: String? = null,
  val audience: String = "both",
  /** 0.4.7: who is talking, see [PartialMessage.speaker] */
  val speaker: String? = null,
) : ServerMessage

@Serializable
@SerialName("error")
data class ErrorMessage(val message: String) : ServerMessage

val wireJson = Json {
  ignoreUnknownKeys = true
  classDiscriminator = "type"
  encodeDefaults = true
}

fun ServerMessage.toJson(): String = wireJson.encodeToString(ServerMessage.serializer(), this)
