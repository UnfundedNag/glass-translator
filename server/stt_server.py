#!/usr/bin/env python3
"""stt-service: speech-to-text on an NVIDIA GPU for Glass Translator's lab-server option.

Setup: see server/README.md. Settings come from the environment:
  STT_MODEL_DIR   folder with the onnx-asr Parakeet TDT 0.6B v3 model (default ./parakeet-tdt-0.6b-v3-onnx)
  STT_TOKEN_FILE  file holding the shared Bearer token (default ./token)
  STT_PORT        listen port (default 8791)

POST /stt   body = 16 kHz mono s16le PCM (max 30 s), header Authorization: Bearer <token>
            -> {"text": "...", "ms": decode ms, "audio_ms": n}
GET  /ping  -> {"ok": true}            (round-trip probe, no auth)
POST /ping  -> {"bytes": n}            (upload timing probe, no auth, body discarded)

Model: NVIDIA Parakeet TDT 0.6B v3 (the phone runs the int8 build of the same model), fp32 ONNX via onnx-asr on
onnxruntime-gpu (CUDA 13 libs from pip). ~20-35 ms for 4-8 s of audio. int8 on CUDA was slower than the CPU (1-2.7 s).
Transcripts are never logged or stored: only lengths and timings.
"""
import hmac, http.server, json, logging, os, socketserver, threading, time
import numpy as np
import onnxruntime as ort

ort.preload_dlls()
import onnx_asr

MODEL_DIR = os.environ.get('STT_MODEL_DIR', 'parakeet-tdt-0.6b-v3-onnx')
PORT = int(os.environ.get('STT_PORT', '8791'))
TOKEN = open(os.environ.get('STT_TOKEN_FILE', 'token')).read().strip()
MAX_BYTES = 30 * 16000 * 2
logging.basicConfig(level=logging.INFO, format='%(message)s')
log = logging.getLogger('stt')

opts = ort.SessionOptions()
opts.intra_op_num_threads = 2            # explicit: avoids the affinity warning in the container
model = onnx_asr.load_model('nemo-parakeet-tdt-0.6b-v3', MODEL_DIR, sess_options=opts,
                            providers=[('CUDAExecutionProvider', {'cudnn_conv_algo_search': 'HEURISTIC'}), 'CPUExecutionProvider'])
# ONE thread runs the model: onnxruntime keeps CUDA state per calling thread, and the HTTP server makes a thread per
# connection, so every new connection paid ~180 ms of first-call setup. A single worker keeps all of it warm.
from concurrent.futures import ThreadPoolExecutor
worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix='gpu')


def recognize(pcm: bytes):
    return worker.submit(_recognize, pcm).result(timeout=20)


def _recognize(pcm: bytes):
    a = np.frombuffer(pcm, np.int16).astype(np.float32) / 32768
    if len(a) < 1600:                    # < 0.1 s: nothing to say
        return '', 0.0
    # pad with silence to a multiple of 2 s: CUDA tunes kernels per input length (first call of a new length ~150 ms,
    # then ~30 ms) and keeps only about 8 lengths, so 6 fixed lengths (2-12 s), warmed up at start, stay fast
    a = np.pad(a, (0, -len(a) % 32000))
    t = time.perf_counter()
    text = model.recognize(a, sample_rate=16000)
    return text, (time.perf_counter() - t) * 1000


t0 = time.perf_counter()
for sec in range(2, 13, 2):                    # warm up 2, 4 ... 12 s (the phone cuts utterances at 8 s)
    recognize((np.random.default_rng(sec).standard_normal(sec * 16000) * 300).astype(np.int16).tobytes())   # zeros did not warm up
log.info('stt-service ready on :%d (warm-up %.1f s)', PORT, time.perf_counter() - t0)


class H(http.server.BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'        # keep-alive: the phone reuses one connection

    def log_message(self, *a):
        pass

    def _send(self, code, obj):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def _body(self, limit):
        n = int(self.headers.get('Content-Length', 0) or 0)
        if n > limit:
            self.rfile.read(n)
            return None
        return self.rfile.read(n)

    def do_GET(self):
        self._send(200, {'ok': True}) if self.path.rstrip('/') == '/ping' else self._send(404, {'error': 'not found'})

    def do_POST(self):
        p = self.path.split('?')[0].rstrip('/')
        if p == '/ping':
            b = self._body(65536)
            return self._send(200, {'bytes': len(b or b'')})
        if p != '/stt':
            return self._send(404, {'error': 'not found'})
        tok = self.headers.get('Authorization', '').removeprefix('Bearer ').strip()
        if not hmac.compare_digest(tok, TOKEN):
            self._body(MAX_BYTES * 2)
            log.info('401 from %s', self.client_address[0])
            return self._send(401, {'error': 'unauthorized'})
        b = self._body(MAX_BYTES)
        if b is None:
            return self._send(413, {'error': 'max 30 s of audio'})
        try:
            text, ms = recognize(b)
        except Exception as e:  # noqa: BLE001
            log.warning('decode failed: %r', e)
            return self._send(500, {'error': 'decode failed'})
        audio_ms = len(b) * 1000 // 32000
        log.info('stt %s: %d ms audio in %.0f ms', self.client_address[0], audio_ms, ms)
        self._send(200, {'text': text, 'ms': round(ms), 'audio_ms': audio_ms})


class Server(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


Server(('0.0.0.0', PORT), H).serve_forever()
