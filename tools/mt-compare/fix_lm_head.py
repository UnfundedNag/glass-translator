"""Speed fix for int8 seq2seq decoders with TIED embeddings (all Xenova opus-mt / m2m100 / nllb exports, and optimum
exports when `accelerate` dedups weights).

The output projection there is MatMul(h, DequantizeLinear(Transpose(shared_int8))): on EVERY decoding step
onnxruntime dequantizes the whole embedding to fp32 (65001x512 for opus-mt, 256206x1024 for NLLB) and then runs an
fp32 MatMul. ORT profiling of the shipped opus-mt-ROMANCE-en decoder: ~40% of decode time in that DequantizeLinear,
~9% in the fp32 MatMul; for NLLB-600M ~45% + 10%.

This rewrites each such MatMul into com.microsoft DynamicQuantizeMatMul(h, shared_int8_T, scale, zero_point) - the
same op the quantizer already uses for every other layer - with a pre-transposed int8 copy of the embedding.
Weights and numerics are the same int8 values; costs one extra int8 copy of the embedding on disk (+33 MB opus-mt,
+56 MB tc-big, +262 MB NLLB). Works inside the merged decoder's If-branches.

  python fix_lm_head.py <in.onnx> <out.onnx>
"""
import sys
import numpy as np, onnx
from onnx import helper, numpy_helper

src, dst = sys.argv[1:3]
m = onnx.load(src)
inits = {i.name: i for i in m.graph.initializer}
made, fixed, drop = {}, 0, set()


def consumers(g, name):
    n = 0
    for c in g.node:
        n += list(c.input).count(name)
        for a in c.attribute:
            if a.g is not None and a.g.node:
                n += consumers(a.g, name)
    return n


def fix(g):
    global fixed
    for n in g.node:
        for a in n.attribute:
            if a.g is not None and a.g.node:
                fix(a.g)
    prod = {o: n for n in g.node for o in n.output}
    for i, n in enumerate(list(g.node)):
        if n.op_type != "MatMul" or n.input[1] not in prod:
            continue
        dq = prod[n.input[1]]
        if dq.op_type != "DequantizeLinear" or dq.input[0] not in prod:
            continue
        tr = prod[dq.input[0]]
        if tr.op_type != "Transpose" or tr.input[0] not in inits:
            continue
        q = tr.input[0]
        if q not in made:
            arr = numpy_helper.to_array(inits[q])
            perm = next((list(a.ints) for a in tr.attribute if a.name == "perm"), None)
            t = numpy_helper.from_array(np.ascontiguousarray(np.transpose(arr, perm)), q + "_T")
            m.graph.initializer.append(t)
            made[q] = t.name
        new = helper.make_node("DynamicQuantizeMatMul", [n.input[0], made[q], dq.input[1], dq.input[2]],
                               list(n.output), name=n.name + "_dqmm", domain="com.microsoft")
        g.node.remove(n)
        g.node.insert(i, new)
        fixed += 1
        drop.update([dq.name, tr.name])


def prune(g):
    """Remove the now-unused DequantizeLinear / Transpose (ORT still runs dead nodes inside If-branches)."""
    removed = 0
    for n in list(g.node):
        for a in n.attribute:
            if a.g is not None and a.g.node:
                removed += prune(a.g)
        if n.name in drop and consumers(m.graph, n.output[0]) == 0:
            g.node.remove(n); removed += 1
    return removed


fix(m.graph)
while prune(m.graph):  # after ALL rewrites: both If-branches share these tensor names
    pass
if not any(o.domain == "com.microsoft" for o in m.opset_import):
    m.opset_import.append(helper.make_opsetid("com.microsoft", 1))
onnx.save(m, dst)
print(f"fix_lm_head: rewrote {fixed} MatMul(s), new initializers {list(made.values())}")
