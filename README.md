# Glass Translator (beta)

**Offline, live English ↔ Brazilian Portuguese translation on Even Realities G2 glasses.** Speech recognition and
translation run entirely on your Android phone. After a one-time model download it needs no internet, no account
and no subscription.

> **Very much beta.** It works at a restaurant table for its author, and it is rough everywhere else: one language
> pair, a developer-style settings screen, and a glasses app that is still a test harness. It is published as a
> starting point. Issues, ideas and pull requests are welcome.

## How it works

```
glasses mic ──BLE──▶ Even app ─ Hub web app (hub-probe/) ──ws://127.0.0.1:8790──▶ Glass Translator (Android app)
phone mic ───────────────────────────────────────────────────────────────────▶   voice detection per mic (Silero VAD)
                                                                                   speech to text (Parakeet v3, sherpa-onnx)
lens text ◀── Hub web app ◀── partial / final results ◀────────────────────────   translation (Marian / Opus-MT, onnxruntime)
```

- **Android app** (`app/`, Kotlin): listens to the glasses mic (through the Hub web app) and optionally the phone
  mic, transcribes, translates and sends the text back. Everything stays on the phone; the WebSocket listens on
  127.0.0.1 only.
- **Glasses side** (`hub-probe/`, TypeScript): an Even Hub web app that streams the glasses mic to the Android app
  and draws results on the lens. It is a test harness, not the finished glasses app.

## What works today

- **Two modes.** *Single*: one direction (EN→PT or PT→EN) on the lens. *Conversation*: what's said in Portuguese
  appears on the lens in English for the wearer; what's said in English appears on the phone in Portuguese, to show
  the other person. Routing is by language, not by microphone (both mics hear everyone).
- **Live text:** the lens updates every 2 s (or 4 s) while someone is still talking, then shows the final sentence.
  Switch it off to save battery; then each sentence appears once, when the speaker pauses.
- **Translation choice:** *Better* (Helsinki-NLP tc-bible-big, about 670 MB), *Fast* (Opus-MT with a fix that makes
  it about 3x faster, about 300 MB), or *Original* (Opus-MT as published).
- **Restaurant noise:** optional noise removal (GTCRN or DPDFNet2), a noise guard against phantom words, and long
  utterances cut at natural pauses so the lens doesn't fall behind. Noise removal is skipped in quiet stretches, and
  if DPDFNet2 can't keep up on a warm phone, that mic switches to the lighter GTCRN for the rest of the session.
- **Optional GPU speech server:** on Wi-Fi (or always), speech recognition can run on your own NVIDIA GPU server
  instead of the phone (see below). The app picks the faster path for each sentence and falls back to the phone
  within about half a second if the server is slow or unreachable.
- **Who is talking (experimental):** save a voice, label lines on the lens ("Ana: …"), or show only one person.
  Voiceprints are stored on the phone only.
- **Diagnostics:** mic levels, timings, per-thread CPU, battery and temperature in a once-a-minute status line, crash reasons, and a "record 30 s" switch that saves raw mic audio to the
  phone's Download folder for tuning (nothing is uploaded).

## Known rough edges

- English ↔ Brazilian Portuguese only. Other Marian language pairs should drop in, but nobody has tried.
- The settings screen is a developer screen.
- Tested on one phone (a Pixel on GrapheneOS, no Google Play services). arm64 only.
- Heat and battery: on the author's Pixel, about 13-14% of the battery per hour of nonstop conversation with live
  text on and everything on the phone. Two mics with heavy noise removal is a lot more work. One mic is the default.
- Speaker labels need a few seconds of speech and get confused in crowds.

## Install

**Android app:** download `glass-translator-<version>.apk` from [Releases](../../releases) and install it (allow
installs from your browser or file manager). Android 12 or newer, arm64. Open it, grant the microphone and
notification permissions, and download the models from the app (about 1.4 GB for speech recognition plus Better translation,
or about 1 GB with Fast; use Wi-Fi).

**Glasses side:** Glass Translator is not in the Even Hub store yet. Build and install `hub-probe/` yourself
(Node 22):

```sh
cd hub-probe && npm ci && npm run pack        # -> translator-probe.ehpk
```

Then either scan it from the Even Hub developer section (`npx evenhub qr --url http://<computer-ip>:5173` while
`npm run dev` runs), or upload the `.ehpk` as a private build at [hub.evenrealities.com](https://hub.evenrealities.com)
and install it from **Me → Apps → Private builds** in the Even app. Change `package_id` in `hub-probe/app.json` to
your own first; package ids are unique across Even Hub.

Because everything runs on the phone and the Hub app only talks to 127.0.0.1, this is the one kind of G2 app that
could become a normal public Even Hub listing later.

## Build the Android app

JDK 17, Android SDK with `compileSdk` 37. `scripts/fetch-deps.sh` downloads the sherpa-onnx native library.

```sh
scripts/fetch-deps.sh
./gradlew testDebugUnitTest        # MtGoldenTest also needs the MT models in $MT_MODELS
./gradlew assembleRelease          # signed with your debug key unless keystore.properties exists
```

Note: an APK you build yourself has a different signature from the release APK, so Android won't install one over
the other; uninstall first (that deletes saved voices and settings).

## Optional: GPU speech server

`server/stt_server.py` runs the same Parakeet v3 model (full precision) on an NVIDIA GPU: about 20-45 ms per
sentence on an RTX 3090, against 0.3-1 s on a phone. It never logs or stores what was said.

```sh
python3 -m venv venv && venv/bin/pip install "onnxruntime-gpu[cuda,cudnn]" onnx-asr numpy huggingface_hub
venv/bin/python -c "from huggingface_hub import snapshot_download as d; d('istupakov/parakeet-tdt-0.6b-v3-onnx', local_dir='parakeet-tdt-0.6b-v3-onnx')"
openssl rand -hex 24 > token && chmod 600 token
venv/bin/python stt_server.py          # STT_MODEL_DIR, STT_TOKEN_FILE, STT_PORT (default 8791)
```

`server/stt-service.service` is a systemd unit for `/opt/stt-service`. In the app, open **Lab speech server**,
enter the URL and the token, and choose *Wi-Fi only* or *Always*.

**The URL must be https.** The app allows no plain-http traffic, so put the server behind a reverse proxy with a
certificate (Caddy, nginx, Tailscale serve, ...). Keep it on your LAN or VPN: the token is the only protection.
Only finished utterances are sent (16 kHz PCM, a few seconds each) and only while someone is speaking; voice
detection, translation and noise removal stay on the phone.

## Where this could go

Directions under consideration, roughly in order: a real glasses app with a proper UI instead of the test harness;
a phone UI made for people rather than developers; more language pairs; better handling of groups and noisy rooms;
a public Even Hub listing. If one of these matters to you, open an issue.

## Models and licenses

The app code is MIT (see LICENSE). Models are downloaded by the app at first use and checked against SHA-256 hashes
pinned in `core/Models.kt`. The one model in the APK is a 550 KB GTCRN re-export (`app/src/main/assets/gtcrn_t16.onnx`,
see `tools/gtcrn-chunk/`).

| Model | Used for | License | Source |
|---|---|---|---|
| Silero VAD | voice detection | MIT | snakers4/silero-vad |
| Parakeet TDT 0.6B v3 | speech to text (default) | CC-BY-4.0 | NVIDIA, via sherpa-onnx |
| Whisper small / turbo | speech to text (optional) | MIT | OpenAI, via sherpa-onnx |
| Opus-MT en↔ROMANCE | translation (Original; Fast = same weights, re-exported) | Apache-2.0 | Helsinki-NLP |
| opus-mt-tc-bible-big (deu_eng_fra_por_spa-itc, roa-en) | translation (Better), int8 ONNX export | Apache-2.0 | Helsinki-NLP |
| 3D-Speaker embeddings | who is talking | Apache-2.0 | 3D-Speaker, via sherpa-onnx |
| GTCRN | noise removal (optional); bundled 16-frame re-export | MIT | Xiaobin-Rong/gtcrn |
| DPDFNet2 | noise removal (optional) | see upstream | downloaded from upstream, not redistributed |

The Fast and Better translation files are re-exports made with `tools/mt-compare` and are hosted as assets of this
repo's `models-2026-12-28` release, under their original Apache-2.0 license. Evaluation notes and scripts for the
model choices are in `tools/`.

Not affiliated with Even Realities.
