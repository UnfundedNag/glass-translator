// Translator probe (spike): answers "can a Hub app reach a local server on the phone, and what audio does it get?"
// Runs every test automatically on open. Lens: short summary. Phone screen: full log. Results are also POSTed to the
// Termux probe server (probe_server.py) on 127.0.0.1:8765 if that is reachable.
import {
  AudioInputSource, CreateStartUpPageContainer, StartUpPageCreateResult, TextContainerProperty, TextContainerUpgrade,
  waitForEvenAppBridge,
  type EvenAppBridge,
} from '@evenrealities/even_hub_sdk'

const ALLOWED = 'http://127.0.0.1:8765'   // in the manifest whitelist
const NOT_ALLOWED = 'http://127.0.0.1:8766' // same server, NOT whitelisted -> tells us if the whitelist is enforced
const W = 576, H = 288

const results: Record<string, unknown> = { probe: '0.1.0', started: new Date().toISOString() }
const lens: string[] = []
const logEl = document.getElementById('log')!

function log(key: string, value: unknown) {
  results[key] = value
  const line = `${key}: ${typeof value === 'string' ? value : JSON.stringify(value)}`
  logEl.textContent += line + '\n'
  console.log(line)
}

const cspViolations: string[] = []
document.addEventListener('securitypolicyviolation', (e) => {
  cspViolations.push(`${e.violatedDirective} blocked ${e.blockedURI}`)
})

function withTimeout<T>(p: Promise<T>, ms: number): Promise<T> {
  return Promise.race([p, new Promise<T>((_, rej) => setTimeout(() => rej(new Error(`timeout ${ms}ms`)), ms))])
}

async function testFetch(url: string, init: RequestInit = {}) {
  const t0 = performance.now()
  try {
    const r = await withTimeout(fetch(url, { cache: 'no-store', ...init }), 4000)
    const body = (await r.text()).slice(0, 80)
    return { ok: r.ok, status: r.status, ms: Math.round(performance.now() - t0), body }
  } catch (e) {
    return { ok: false, ms: Math.round(performance.now() - t0), error: String(e) }
  }
}

function openWs(url: string): Promise<WebSocket> {
  return withTimeout(new Promise<WebSocket>((res, rej) => {
    const ws = new WebSocket(url)
    ws.binaryType = 'arraybuffer'
    ws.onopen = () => res(ws)
    ws.onerror = () => rej(new Error('ws error'))
    ws.onclose = (e) => rej(new Error(`ws closed code=${e.code}`))
  }), 4000)
}

async function testWs(url: string) {
  const t0 = performance.now()
  let ws: WebSocket
  try {
    ws = await openWs(url)
  } catch (e) {
    return { ok: false, ms: Math.round(performance.now() - t0), error: String(e) }
  }
  const openMs = Math.round(performance.now() - t0)
  // 20 round trips of a 3200-byte binary frame (= 100 ms of 16 kHz 16-bit mono audio)
  const rtts: number[] = []
  try {
    for (let i = 0; i < 20; i++) {
      const s = performance.now()
      const got = new Promise<void>((res) => { ws.onmessage = () => res() })
      ws.send(new Uint8Array(3200))
      await withTimeout(got, 2000)
      rtts.push(performance.now() - s)
    }
  } catch (e) {
    ws.close()
    return { ok: false, openMs, echoed: rtts.length, error: String(e) }
  }
  ws.close()
  rtts.sort((a, b) => a - b)
  return { ok: true, openMs, rttMedianMs: +rtts[10].toFixed(1), rttMaxMs: +rtts[19].toFixed(1) }
}

let started = false
async function showLens(bridge: EvenAppBridge, text: string) {
  if (!started) {
    const r = await bridge.createStartUpPageContainer(new CreateStartUpPageContainer({
      containerTotalNum: 1,
      textObject: [new TextContainerProperty({
        xPosition: 0, yPosition: 0, width: W, height: H, borderWidth: 0, paddingLength: 4,
        containerID: 1, containerName: 'main', content: text, isEventCapture: 1,
      })],
    }))
    started = r === StartUpPageCreateResult.success
    log('lens.startup', r === StartUpPageCreateResult.success ? 'success' : `failed (${r})`)
    return
  }
  return bridge.textContainerUpgrade(new TextContainerUpgrade({ containerID: 1, containerName: "main", content: text }))
}

async function lensLine(bridge: EvenAppBridge, line: string) {
  lens.push(line)
  await showLens(bridge, lens.slice(-8).join('\n'))
}

// Capture `seconds` of audio from one mic; optionally stream every frame to the probe server's /audio socket.
async function testAudio(bridge: EvenAppBridge, source: AudioInputSource, seconds: number, sink: WebSocket | null) {
  const frames: number[] = []
  const roles: Record<string, number> = {}
  const dirs = new Set<number | null>()
  let peak = 0, first = 0, last = 0
  const unsub = bridge.onEvenHubEvent((ev) => {
    const a = ev.audioEvent
    if (!a || a.source !== source) return
    const now = performance.now()
    if (!first) first = now
    last = now
    frames.push(a.audioPcm.length)
    roles[a.speakerRole] = (roles[a.speakerRole] ?? 0) + 1
    if (dirs.size < 20) dirs.add(a.direction)
    const v = new DataView(a.audioPcm.buffer, a.audioPcm.byteOffset, a.audioPcm.byteLength)
    for (let i = 0; i + 1 < a.audioPcm.length; i += 2) peak = Math.max(peak, Math.abs(v.getInt16(i, true)))
    if (sink && sink.readyState === WebSocket.OPEN) sink.send(new Uint8Array(a.audioPcm))
  })
  let ok: boolean
  try {
    ok = await bridge.audioControl(true, source)
  } catch (e) {
    unsub()
    return { audioControl: 'threw ' + String(e) }
  }
  await new Promise((r) => setTimeout(r, seconds * 1000))
  await bridge.audioControl(false).catch(() => undefined)
  unsub()
  const bytes = frames.reduce((s, n) => s + n, 0)
  const span = (last - first) / 1000
  const bps = span > 0 ? bytes / span : 0
  return {
    audioControl: ok,
    frames: frames.length,
    frameBytes: [...new Set(frames)].slice(0, 5),
    bytesPerSec: Math.round(bps),
    // if the PCM is 16-bit mono, sample rate = bytes/sec / 2 (expect ~16000)
    impliedRateIf16bitMono: Math.round(bps / 2),
    peakInt16LE: peak,
    speakerRoles: roles,
    directionsSeen: [...dirs],
  }
}

async function main() {
  log('origin', location.origin)
  log('href', location.href)
  log('userAgent', navigator.userAgent)
  log('isSecureContext', isSecureContext)
  log('getUserMedia exists', !!navigator.mediaDevices?.getUserMedia)
  log('onLine', navigator.onLine)

  const bridge = await waitForEvenAppBridge()
  await lensLine(bridge, `Probe 0.1 ${location.origin}`)

  // Q1: local HTTP + WebSocket
  const f1 = await testFetch(`${ALLOWED}/ping`); log('fetch 8765 (whitelisted)', f1)
  const f2 = await testFetch(`${NOT_ALLOWED}/ping`); log('fetch 8766 (NOT whitelisted)', f2)
  const f3 = await testFetch('http://localhost:8765/ping'); log('fetch localhost:8765', f3)
  await lensLine(bridge, `fetch 8765 ${f1.ok ? 'OK ' + f1.ms + 'ms' : 'FAIL'} | 8766 ${f2.ok ? 'OK' : 'FAIL'}`)
  const w1 = await testWs('ws://127.0.0.1:8765/ws'); log('ws 8765 (whitelisted)', w1)
  const w2 = await testWs('ws://127.0.0.1:8766/ws'); log('ws 8766 (NOT whitelisted)', w2)
  await lensLine(bridge, `ws 8765 ${w1.ok ? 'OK rtt ' + (w1 as any).rttMedianMs + 'ms' : 'FAIL'} | 8766 ${w2.ok ? 'OK' : 'FAIL'}`)

  // Q2: audio. Glasses mic is streamed to the server (if reachable) so we can check the format by ear.
  await lensLine(bridge, 'Audio: speak now (glasses mic, 6s)')
  let sink: WebSocket | null = null
  try { sink = await openWs('ws://127.0.0.1:8765/audio?src=glasses') } catch { /* no server: stats only */ }
  const ag = await testAudio(bridge, AudioInputSource.Glasses, 6, sink); log('audio glasses', ag)
  sink?.close()
  await lensLine(bridge, `glasses mic: ${ag.frames ?? 0} frames ~${ag.impliedRateIf16bitMono ?? 0}Hz`)
  await lensLine(bridge, 'Audio: speak now (phone mic, 4s)')
  const ap = await testAudio(bridge, AudioInputSource.Phone, 4, null); log('audio phone', ap)
  await lensLine(bridge, `phone mic: ${ap.frames ?? 0} frames ~${ap.impliedRateIf16bitMono ?? 0}Hz`)

  // getUserMedia: does the WebView allow it at all?
  try {
    const s = await withTimeout(navigator.mediaDevices.getUserMedia({ audio: true }), 8000)
    log('getUserMedia', 'granted: ' + s.getAudioTracks().map((t) => t.label).join(','))
    s.getTracks().forEach((t) => t.stop())
  } catch (e) {
    log('getUserMedia', 'failed: ' + String(e))
  }

  // Q3: display. Update rate first, then a numbered-line / ruler screen to count what fits.
  const times: number[] = []
  for (let i = 0; i < 30; i++) {
    const s = performance.now()
    await showLens(bridge, `Update-rate test ${i + 1}/30\nThe quick brown fox jumps over the lazy dog ${i}`)
    times.push(performance.now() - s)
  }
  times.sort((a, b) => a - b)
  log('lens update ms', { median: Math.round(times[15]), max: Math.round(times[29]) })

  log('cspViolations', cspViolations)
  // text/plain POST is a CORS "simple request": no preflight needed
  const rep = await testFetch(`${ALLOWED}/report`, {
    method: 'POST', headers: { 'Content-Type': 'text/plain' }, body: JSON.stringify(results, null, 1),
  })
  log('report saved on server', rep.ok)

  const ruler = '1234567890'.repeat(8)
  const lines = Array.from({ length: 14 }, (_, i) => (i === 0 ? ruler : `line ${i + 1} - count how many you can see`))
  await showLens(bridge, lines.join('\n'))
  logEl.textContent += '\nDONE. Lens now shows a ruler + numbered lines: note the last full digit and last line number.\n'
}

main().catch((e) => log('FATAL', String(e)))
