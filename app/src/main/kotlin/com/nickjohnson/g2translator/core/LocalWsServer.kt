package com.nickjohnson.g2translator.core

import java.net.InetSocketAddress
import java.nio.ByteBuffer
import org.java_websocket.WebSocket
import org.java_websocket.handshake.ClientHandshake
import org.java_websocket.server.WebSocketServer

/**
 * WebSocket server on LOOPBACK ONLY (127.0.0.1): the Even Hub app on the same phone connects to it. Never binds to
 * other interfaces, so nothing on Wi-Fi/WireGuard can reach it.
 */
class LocalWsServer(
  private val pipeline: Pipeline,
  port: Int = PORT,
  private val log: (String) -> Unit = {},
) : WebSocketServer(InetSocketAddress("127.0.0.1", port)) {

  init {
    isReuseAddr = true
    connectionLostTimeout = 30
    pipeline.outputs = ::broadcastMessage
  }

  private fun broadcastMessage(msg: ServerMessage) {
    if (connections.isNotEmpty()) broadcast(msg.toJson())
  }

  override fun onOpen(conn: WebSocket, handshake: ClientHandshake) {
    log("client connected origin=${handshake.getFieldValue("Origin")}")
    pipeline.setClients(connections.size)
    conn.send(pipeline.status().toJson())
  }

  override fun onClose(conn: WebSocket, code: Int, reason: String?, remote: Boolean) {
    log("client closed code=$code")
    pipeline.setClients(connections.size)
    if (connections.isEmpty()) pipeline.sourceStopped(Source.GLASSES_WS)
  }

  override fun onMessage(conn: WebSocket, message: String) {
    val msg = try {
      wireJson.decodeFromString(ClientMessage.serializer(), message)
    } catch (e: Exception) {
      conn.send(ErrorMessage("bad json: ${e.message?.take(80)}").toJson())
      return
    }
    when (msg.type) {
      "hello" -> conn.send(pipeline.status().toJson())
      "direction" -> {
        val d = msg.value?.let(Direction::fromWire)
        if (d == null) conn.send(ErrorMessage("direction must be en-pt or pt-en").toJson()) else pipeline.setMode(Mode.Single(d))
      }
      "flush" -> pipeline.flush()
      "mic" -> pipeline.setGlassesMic((msg.value ?: "?") + (msg.frames?.let { ", $it frames/5 s" } ?: ""))
      else -> conn.send(ErrorMessage("unknown type ${msg.type}").toJson())
    }
  }

  override fun onMessage(conn: WebSocket, bytes: ByteBuffer) {
    val arr = ByteArray(bytes.remaining())
    bytes.get(arr)
    pipeline.accept(Source.GLASSES_WS, pcm16leToShorts(arr))
  }

  override fun onError(conn: WebSocket?, ex: Exception) {
    log("ws error: $ex")
  }

  override fun onStart() {
    log("listening on 127.0.0.1:$port")
  }
}
