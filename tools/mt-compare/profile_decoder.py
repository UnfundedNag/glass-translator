"""Per-op onnxruntime profile of 12 greedy decoder steps (random encoder states, 1 thread): shows where decode time
goes. This is how the tied-embedding DequantizeLinear problem (fix_lm_head.py) was found.

  python profile_decoder.py /root/mt-work/onnx/<model-dir>
"""
import collections, json, os, sys
import numpy as np, onnxruntime as ort

d = sys.argv[1]
so = ort.SessionOptions(); so.intra_op_num_threads = 1; so.enable_profiling = True
so.profile_file_prefix = "/tmp/ortprof"
dec = ort.InferenceSession(f"{d}/decoder_model_merged_quantized.onnx", so, providers=["CPUExecutionProvider"])
ins = {i.name: i for i in dec.get_inputs()}
H = json.load(open(f"{d}/config.json"))["d_model"]
L = 14
h = np.random.randn(1, L, H).astype(np.float32); mask = np.ones((1, L), dtype=np.int64)
past = {n: np.zeros([1 if k == 0 else (0 if isinstance(s, str) else s) for k, s in enumerate(i.shape)], np.float32)
        for n, i in ins.items() if n.startswith("past")}
outs = [o.name for o in dec.get_outputs()]
for step in range(12):
    r = dict(zip(outs, dec.run(None, {"input_ids": np.array([[5]], np.int64), "encoder_attention_mask": mask,
                                       "encoder_hidden_states": h, "use_cache_branch": np.array([step > 0]), **past})))
    for n in past:
        if not (".encoder." in n and step > 0):
            past[n] = r[n.replace("past_key_values", "present")]
p = dec.end_profiling()
ev = [e for e in json.load(open(p)) if e.get("cat") == "Node" and e["name"].endswith("_kernel_time")]
os.remove(p)
by_op, by_node = collections.Counter(), collections.Counter()
for e in ev:
    by_op[e["args"]["op_name"]] += e["dur"]; by_node[e["name"]] += e["dur"]
print(os.path.basename(d.rstrip("/")), "| node time us (the If op includes its branch):", by_op.most_common(6))
print("  top nodes:", by_node.most_common(4))
