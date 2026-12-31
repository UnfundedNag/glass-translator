"""Reference for GtcrnDenoiserTest: the same streaming STFT + chunked GTCRN in numpy.
python -I gtcrn_ref.py <gtcrn_t16.onnx> <out .f32>   (input = the LCG test signal, 2 s)"""
import sys, numpy as np, onnxruntime as ort
N, HOP, T = 512, 256, 16
def signal(n):
    s, out = 12345, np.zeros(n, np.float32)
    for i in range(n):
        s = (s * 1103515245 + 12345) % 2**31
        out[i] = np.float32(0.3 * np.sin(2 * np.pi * 220 * i / 16000) + 0.1 * (s / 2**31 - 0.5))
    return out
x = signal(32000)
win = np.sqrt(0.5 - 0.5 * np.cos(2 * np.pi * np.arange(N) / N)).astype(np.float32)
sess = ort.InferenceSession(sys.argv[1], providers=['CPUExecutionProvider'])
cache = [np.zeros(s, np.float32) for s in ([2,1,16,16,33],[2,3,1,1,16],[2,1,33,16])]
frame = np.zeros(N, np.float32); tail = np.zeros(HOP, np.float32); spec = np.zeros((1,257,T,2), np.float32)
out, t = [], 0
for h in range(len(x) // HOP):
    frame = np.concatenate([frame[HOP:], x[h*HOP:(h+1)*HOP]])
    X = np.fft.rfft((frame * win).astype(np.float64))
    spec[0, :, t, 0], spec[0, :, t, 1] = X.real, X.imag
    t += 1
    if t == T:
        t = 0
        enh, *cache = sess.run(None, {'mix': spec, 'conv_cache': cache[0], 'tra_cache': cache[1], 'inter_cache': cache[2]})
        for k in range(T):
            Y = enh[0, :, k, 0].astype(np.float64) + 1j * enh[0, :, k, 1]
            Y[0] = Y[0].real; Y[-1] = Y[-1].real
            y = np.fft.irfft(Y, N).astype(np.float32) * win
            out.append(tail + y[:HOP]); tail = y[HOP:].copy()
np.concatenate(out).astype('<f4').tofile(sys.argv[2])
print('wrote', len(out) * HOP, 'samples')
