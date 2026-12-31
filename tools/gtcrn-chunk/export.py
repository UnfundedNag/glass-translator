"""Export GTCRN's streaming model with T frames per call (instead of 1) and check it against the per-frame model.
Run: python -I gtcrn_chunk_export.py <gtcrn repo>/stream <out dir> <noisy wav> <reference per-frame onnx>"""
import sys, os, time, numpy as np
src, out, wav, ref_onnx = sys.argv[1:5]
sys.path.insert(0, src)
import torch, soundfile as sf, onnxruntime as ort
import modules.convolution as conv

def conv2d_fwd(self, x, cache):          # upstream keeps inp[:, :, 1:] = assumes 1 frame per call
    inp = torch.cat([cache, x], dim=2)
    return self.Conv2d(inp), inp[:, :, x.shape[2]:]
conv.StreamConv2d.forward = conv2d_fwd
_orig_tr = conv.StreamConvTranspose2d.forward
def convtr_fwd(self, x, cache):
    T = x.shape[2]
    outp, _ = _orig_tr(self, x, cache)
    return outp, torch.cat([cache, x], dim=2)[:, :, T:]
conv.StreamConvTranspose2d.forward = convtr_fwd

import gtcrn_stream as gs
from gtcrn import GTCRN
from modules.convert import convert_to_stream
torch.set_num_threads(1)
model = GTCRN().eval()
model.load_state_dict(torch.load(os.path.join(src, 'onnx_models/model_trained_on_dns3.tar'), map_location='cpu')['model'])
sm = gs.StreamGTCRN().eval()
convert_to_stream(sm, model)

x, sr = sf.read(wav, dtype='float32'); assert sr == 16000
if x.ndim > 1: x = x[:, 0]
X = torch.stft(torch.from_numpy(x), 512, 256, 512, torch.hann_window(512).pow(0.5), return_complex=False)[None].numpy()  # (1,257,T,2)
nT = X.shape[2]
def zeros(): return [np.zeros(s, np.float32) for s in ([2,1,16,16,33],[2,3,1,1,16],[2,1,33,16])]

def run(sess, X, T):
    c = zeros(); ys = []
    n = (X.shape[2] // T) * T
    t0 = time.process_time()
    for i in range(0, n, T):
        y, *c = sess.run(None, {'mix': X[:, :, i:i+T], 'conv_cache': c[0], 'tra_cache': c[1], 'inter_cache': c[2]})
        ys.append(y)
    return np.concatenate(ys, 2), time.process_time() - t0, n

so = ort.SessionOptions(); so.intra_op_num_threads = 1; so.inter_op_num_threads = 1
so.add_session_config_entry('session.intra_op.allow_spinning', '0')
ref = ort.InferenceSession(ref_onnx, so, providers=['CPUExecutionProvider'])
yref, tref, n1 = run(ref, X, 1)
secs = lambda n: n * 256 / 16000
print(f'reference per-frame ({os.path.basename(ref_onnx)}): {1000*tref/secs(n1):.0f} ms CPU per s of audio')
os.makedirs(out, exist_ok=True)
for T in (1, 16, 32):
    f = os.path.join(out, f'gtcrn_t{T}.onnx')
    c = [torch.from_numpy(a) for a in zeros()]
    with torch.no_grad():
        torch.onnx.export(sm, (torch.randn(1, 257, T, 2), *c), f, dynamo=False,
            input_names=['mix', 'conv_cache', 'tra_cache', 'inter_cache'],
            output_names=['enh', 'conv_cache_out', 'tra_cache_out', 'inter_cache_out'], opset_version=17)
    try:
        import onnx, onnxsim
        m, ok = onnxsim.simplify(onnx.load(f)); assert ok; onnx.save(m, f)
    except ImportError:
        pass
    s = ort.InferenceSession(f, so, providers=['CPUExecutionProvider'])
    y, t, n = run(s, X, T)
    err = np.abs(y - yref[:, :, :n]).max()
    print(f'T={T:2d}: {1000*t/secs(n):5.0f} ms CPU per s of audio, max diff vs reference {err:.2e}, {os.path.getsize(f)//1024} KB')
