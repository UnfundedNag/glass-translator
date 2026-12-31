"""Convert the 16-frame GTCRN to .tflite with litert-torch and check it against the ONNX export.
python -I gtcrn_tflite.py <gtcrn repo>/stream <gtcrn_t16.onnx> <out .tflite>"""
import sys, os, numpy as np
src, onnx_path, out = sys.argv[1:4]
sys.path.insert(0, src)
import torch
import modules.convolution as conv
def conv2d_fwd(self, x, cache):
    inp = torch.cat([cache, x], dim=2)
    return self.Conv2d(inp), inp[:, :, x.shape[2]:]
conv.StreamConv2d.forward = conv2d_fwd
_orig = conv.StreamConvTranspose2d.forward
def convtr_fwd(self, x, cache):
    outp, _ = _orig(self, x, cache)
    return outp, torch.cat([cache, x], dim=2)[:, :, x.shape[2]:]
conv.StreamConvTranspose2d.forward = convtr_fwd
import gtcrn_stream as gs
from gtcrn import GTCRN
from modules.convert import convert_to_stream
m = GTCRN().eval()
m.load_state_dict(torch.load(os.path.join(src, 'onnx_models/model_trained_on_dns3.tar'), map_location='cpu')['model'])
sm = gs.StreamGTCRN().eval(); convert_to_stream(sm, m)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from deconv_patch import replace_deconvs
print('replaced transposed convs:', replace_deconvs(sm))

class Wrap(torch.nn.Module):        # caches as separate outputs, no in-place writes into inputs
    def __init__(s, sm): super().__init__(); s.sm = sm
    def forward(s, mix, c, t, i):
        y, c2, t2, i2 = s.sm(mix, c.clone(), t.clone(), i.clone())
        return y, c2, t2, i2
T = 16
ex = (torch.randn(1, 257, T, 2), torch.zeros(2,1,16,16,33), torch.zeros(2,3,1,1,16), torch.zeros(2,1,33,16))
import litert_torch
edge = litert_torch.convert(Wrap(sm).eval(), ex)
edge.export(out)
print('tflite', os.path.getsize(out) // 1024, 'KB')

import onnxruntime as ort
from ai_edge_litert.interpreter import Interpreter
rng = np.random.default_rng(0)
x = [a.numpy() for a in ex]; x[0] = rng.standard_normal(x[0].shape).astype(np.float32)
ref = ort.InferenceSession(onnx_path).run(None, dict(zip(['mix','conv_cache','tra_cache','inter_cache'], x)))
it = Interpreter(model_path=out); it.allocate_tensors()
runner = it.get_signature_runner()
ins = runner.get_input_details(); print('inputs', {k: v['shape'].tolist() for k, v in ins.items()})
res = runner(**dict(zip(sorted(ins), x)))   # args are named args_0..args_3 in order
outs = [res[k] for k in sorted(res)]
for a, b in zip(outs, ref): print('out', a.shape, 'max diff', float(np.abs(a - b).max()))
ops = set()
try:
    from ai_edge_litert import schema_py_generated as s  # may not exist; best effort op list
except Exception: pass
print('ops:', sorted({d['op_name'] for d in it._get_ops_details()}))
