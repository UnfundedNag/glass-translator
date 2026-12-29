package com.nickjohnson.g2translator.core

import com.sun.net.httpserver.HttpServer
import java.io.File
import java.io.IOException
import java.net.InetSocketAddress
import java.nio.file.Files
import java.security.MessageDigest
import kotlin.random.Random
import org.junit.After
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Before
import org.junit.Test

class ModelStoreTest {
  private val body = Random(42).nextBytes(300_000)
  private val sha = MessageDigest.getInstance("SHA-256").digest(body).joinToString("") { "%02x".format(it) }
  private lateinit var server: HttpServer
  private lateinit var root: File
  private var honourRange = true
  private val rangesSeen = mutableListOf<String?>()

  @Before fun setUp() {
    root = Files.createTempDirectory("models").toFile()
    server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0).apply {
      createContext("/m.bin") { ex ->
        val range = ex.requestHeaders.getFirst("Range")
        rangesSeen += range
        val from = range?.removePrefix("bytes=")?.substringBefore('-')?.toInt()
        if (from != null && honourRange) {
          ex.sendResponseHeaders(206, (body.size - from).toLong())
          ex.responseBody.use { it.write(body, from, body.size - from) }
        } else {
          ex.sendResponseHeaders(200, body.size.toLong())
          ex.responseBody.use { it.write(body) }
        }
      }
      start()
    }
  }

  @After fun tearDown() {
    server.stop(0)
    root.deleteRecursively()
  }

  private fun spec(sha256: String = sha) = ModelSpec(
    "test", "test", ModelKind.VAD,
    listOf(ModelFile("m.bin", "http://127.0.0.1:${server.address.port}/m.bin", body.size.toLong(), sha256)), "MIT",
  )

  @Test fun installsAndVerifies() {
    val store = ModelStore(root)
    assertFalse(store.isInstalled(spec()))
    var last = 0L
    store.install(spec(), progress = { d, _ -> last = d })
    assertTrue(store.isInstalled(spec()))
    assertEquals(body.size.toLong(), last)
    assertArrayEquals(body, File(store.path(spec(), "m.bin")).readBytes())
  }

  @Test fun resumesPartialDownload() {
    val store = ModelStore(root)
    store.dir(spec()).mkdirs()
    File(store.dir(spec()), "m.bin.part").writeBytes(body.copyOf(100_000))
    store.install(spec())
    assertEquals("bytes=100000-", rangesSeen.single())
    assertArrayEquals(body, File(store.path(spec(), "m.bin")).readBytes())
  }

  @Test fun serverIgnoringRangeStartsOver() {
    honourRange = false
    val store = ModelStore(root)
    store.dir(spec()).mkdirs()
    File(store.dir(spec()), "m.bin.part").writeBytes(body.copyOf(100_000))
    store.install(spec())
    assertArrayEquals(body, File(store.path(spec(), "m.bin")).readBytes())
  }

  @Test fun checksumMismatchFailsAndCleansUp() {
    val store = ModelStore(root)
    val bad = spec("0".repeat(64))
    try {
      store.install(bad)
      fail("expected checksum failure")
    } catch (e: IOException) {
      assertTrue(e.message!!.contains("checksum mismatch"))
    }
    assertFalse(store.isInstalled(bad))
    assertFalse(File(store.dir(bad), "m.bin.part").exists())
    assertFalse(File(store.dir(bad), "m.bin").exists())
  }

  @Test fun catalogIsPinned() {
    for (s in ModelCatalog.all) for (f in s.files) {
      assertEquals("${f.name}: sha256", 64, f.sha256.length)
      assertTrue("${f.name}: url must be https", f.url.startsWith("https://"))
      assertFalse("${f.name}: must be pinned, not main", f.url.contains("/resolve/main/"))
      assertTrue(f.size > 0)
    }
  }
}
