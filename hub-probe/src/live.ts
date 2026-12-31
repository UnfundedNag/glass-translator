// Translator Probe 0.4.4 (phone-hot marker; test client: conversation mode, streaming interims, lens text always fits): streams the glasses mic to the G2 Translator Android app over
// ws://127.0.0.1:8790 and shows its partial/final results on the lens. Throwaway test harness, not the real Hub app.
import {
  AudioInputSource, CreateStartUpPageContainer, StartUpPageCreateResult, TextContainerProperty, TextContainerUpgrade,
  waitForEvenAppBridge, type EvenAppBridge,
} from '@evenrealities/even_hub_sdk'

const URL = 'ws://127.0.0.1:8790/'
const W = 576, H = 288
const logEl = document.getElementById('log')!

type Final = { id: number; text: string; translation: string; timing: { total_ms: number }; audience?: string; source?: string }

let ws: WebSocket | null = null
let header = 'G2 Translator: connecting...'
let partial = ''
let interim: { id: number; translation: string; text: string } | null = null  // streaming, still talking
let lensOriginal = false
let micOk = false
let conversation = false
let mineLine = ''  // conversation: the wearer's own last sentence, shown small for confirmation
const finals: Final[] = []
let framesSent = 0, framesDropped = 0
let micState = 'not opened'  // reported to the app + shown on the lens (tester: no way to know if the glasses mic works)
let micLine = 'mic: not opened'
let started = false
let lastDraw = 0, drawPending = false

function log(s: string) {
  logEl.textContent = `${new Date().toLocaleTimeString()} ${s}\n` + logEl.textContent!.slice(0, 4000)
}

// Lens fits ~10 lines of ~50 characters (ruler test); keep it conservative so the text NEVER overflows and the
// glasses never make it scrollable (tester: "when conversation went quickly I had to scroll").
const CHARS = 46, LINES = 9

function wrap(t: string): string[] {
  const out: string[] = []
  let cur = ''
  for (const w of t.split(/\s+/).filter(Boolean)) {
    if (cur && (cur + ' ' + w).length > CHARS) { out.push(cur); cur = w } else cur = cur ? cur + ' ' + w : w
    while (cur.length > CHARS) { out.push(cur.slice(0, CHARS)); cur = cur.slice(CHARS) }
  }
  if (cur) out.push(cur)
  return out
}

function lensText(): string {
  const top = [header]
  if (!micOk) top.push(micLine)
  let budget = LINES - top.length
  // blocks newest first: the live interim, then finals; each = translation (+ original if switched on)
  const blocks: string[][] = []
  if (interim && interim.translation) blocks.push(wrap(interim.translation).concat(lensOriginal ? wrap('(' + interim.text + ')') : []))
  else if (partial) blocks.push([partial])
  for (const f of finals.slice().reverse()) blocks.push(wrap(f.translation).concat(lensOriginal ? wrap('(' + f.text + ')') : []))
  const shown: string[][] = []
  for (const b of blocks) {
    if (budget <= 0) break
    if (b.length <= budget) { shown.push(b); budget -= b.length; continue }
    // a block too long for what's left: keep its END (the newest words), mark the cut
    shown.push(['…' + b.slice(b.length - budget).join('\n').replace(/^\S*\s?/, '')])
    budget = 0
  }
  return top.concat(shown.reverse().flat()).join('\n')  // newest at the bottom, like subtitles
}

async function draw(bridge: EvenAppBridge) {
  // at most ~8 lens updates/s; the lens takes ~63 ms per update
  const now = performance.now()
  if (now - lastDraw < 120) {
    if (!drawPending) { drawPending = true; setTimeout(() => { drawPending = false; void draw(bridge) }, 130) }
    return
  }
  lastDraw = now
  const content = lensText()
  if (!started) {
    const r = await bridge.createStartUpPageContainer(new CreateStartUpPageContainer({
      containerTotalNum: 1,
      textObject: [new TextContainerProperty({
        xPosition: 0, yPosition: 0, width: W, height: H, borderWidth: 0, paddingLength: 4,
        containerID: 1, containerName: 'main', content, isEventCapture: 1,
      })],
    }))
    started = r === StartUpPageCreateResult.success
    log('lens startup: ' + r)
    return
  }
  await bridge.textContainerUpgrade(new TextContainerUpgrade({ containerID: 1, containerName: 'main', content }))
}

function connect(bridge: EvenAppBridge) {
  const s = new WebSocket(URL)
  s.binaryType = 'arraybuffer'
  s.onopen = () => {
    log('connected')
    s.send(JSON.stringify({ type: 'hello', client: 'translator-probe', version: 1 }))
    s.send(JSON.stringify({ type: 'mic', value: micState }))
  }
  s.onmessage = (ev) => {
    const m = JSON.parse(String(ev.data))
    if (m.type === 'status') {
      conversation = m.mode === 'conversation'
      lensOriginal = !!m.lensOriginal
      header = (conversation ? `${m.theirs}>${m.mine} conversation` : (m.direction === 'pt-en' ? 'PT>EN' : 'EN>PT')) +
        (m.translator === 'none' ? ' | NO TRANSLATION MODEL' : '') + (String(m.engine).startsWith('sherpa') ? '' : ' | NO SPEECH MODEL') +
        ((m.thermal ?? 0) >= 2 ? ' | PHONE HOT' : '')  // 0.4.4: the app slows live text when the phone is hot
      log('status ' + ev.data)
    } else if (m.type === 'partial') {
      if (m.translation !== undefined && m.translation !== null) {
        // streaming interim; in conversation only the ones meant for the lens
        if (!conversation || m.audience !== 'phone') interim = { id: m.id, translation: m.translation, text: m.text }
      } else if (!interim && (!conversation || m.source === 'phone')) {
        partial = m.text
      }
    } else if (m.type === 'final') {
      partial = ''
      if (m.audience !== 'phone') interim = null
      if (m.audience === 'phone') mineLine = m.text  // for the other person; the wearer just sees a confirmation
      else finals.push(m as Final)
      log(`#${m.id} ${m.text} -> ${m.translation} (total ${m.timing.total_ms} ms)`)
    } else if (m.type === 'error') {
      log('server error: ' + m.message)
    }
    void draw(bridge)
  }
  s.onclose = () => {
    if (ws === s) ws = null
    header = 'G2 Translator: not running? retrying...'
    void draw(bridge)
    setTimeout(() => connect(bridge), 2000)
  }
  s.onerror = () => log('ws error (is the Android app service started?)')
  ws = s
}

async function main() {
  log('origin ' + location.origin)
  const bridge = await waitForEvenAppBridge()
  await draw(bridge) // startup page must exist before the glasses mic can open
  bridge.onEvenHubEvent((ev) => {
    const a = ev.audioEvent
    if (!a || a.source !== AudioInputSource.Glasses) return
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(new Uint8Array(a.audioPcm))
      framesSent++
    } else {
      framesDropped++
    }
  })
  let ok = false
  try { ok = await bridge.audioControl(true, AudioInputSource.Glasses) } catch (e) { log('audioControl threw ' + String(e)) }
  micState = ok ? 'on' : 'failed'
  log('glasses mic: ' + micState)
  connect(bridge)
  // every 5 s: tell the app how many frames we really got from the glasses, and show it on the lens
  let lastSent = 0, lastDropped = 0
  setInterval(() => {
    const sent = framesSent - lastSent, dropped = framesDropped - lastDropped
    lastSent = framesSent; lastDropped = framesDropped
    const got = sent + dropped  // frames the glasses delivered in 5 s (expect ~100 = 20/s)
    micLine = `mic: ${micState}, ${got} frames/5s` + (got === 0 ? '  <- NO AUDIO' : '') + (dropped ? ` (${dropped} not sent)` : '')
    micOk = micState === 'on' && got > 50 && dropped === 0  // healthy = hidden, to save lens space
    if (ws && ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify({ type: 'mic', value: micState, frames: got }))
    log(micLine)
    void draw(bridge)
  }, 5000)
}

main().catch((e) => log('FATAL ' + String(e)))
