"""Greedy-decode a file of sentences with an int8 ONNX encoder + merged decoder, mirroring MarianTranslator.kt
(greedy, KV cache, max new tokens = min(256, 3*len(src)+10), pad never chosen for Marian).

  python run_onnx.py <model-key> <input.txt> <output.jsonl> [threads=1] [fp32]
"fp32" uses fp32/encoder_model.onnx + fp32/decoder_model_merged.onnx (only kept for the Xenova prebuilt models).
"""
import json, re, sys, time
import numpy as np, onnxruntime as ort
from models import MODELS, onnx_dir

key, inp, outp = sys.argv[1:4]
threads = int(sys.argv[4]) if len(sys.argv) > 4 else 1
fp32 = len(sys.argv) > 5 and sys.argv[5] == "fp32"
m = MODELS[key]
d = onnx_dir(m)

so = ort.SessionOptions()
so.intra_op_num_threads = threads
so.inter_op_num_threads = 1
so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
ef, df = (f"{d}/fp32/encoder_model.onnx", f"{d}/fp32/decoder_model_merged.onnx") if fp32 else \
    (f"{d}/encoder_model_quantized.onnx", f"{d}/decoder_model_merged_quantized.onnx")
enc = ort.InferenceSession(ef, so, providers=["CPUExecutionProvider"])
dec = ort.InferenceSession(df, so, providers=["CPUExecutionProvider"])
dec_inputs = {i.name: i for i in dec.get_inputs()}
past_names = [n for n in dec_inputs if n.startswith("past_key_values")]
out_names = [o.name for o in dec.get_outputs()]
has_branch = "use_cache_branch" in dec_inputs


def empty_past(n):
    shape = [1 if i == 0 else (0 if isinstance(s, str) or s is None else s) for i, s in enumerate(dec_inputs[n].shape)]
    # dims: [batch, heads, seq, head_dim]; heads/head_dim are fixed ints in the export, seq is symbolic -> 0
    return np.zeros(shape, dtype=np.float32)


if m["kind"] == "marian":
    import sentencepiece as spm
    sp = spm.SentencePieceProcessor(model_file=f"{d}/source.spm")
    vocab = json.load(open(f"{d}/vocab.json"))
    inv = {v: k for k, v in vocab.items()}
    PAD, EOS, UNK = vocab["<pad>"], vocab["</s>"], vocab["<unk>"]

    def encode(text):  # = MarianTranslator.encode
        if m["tag"]:
            text = m["tag"] + " " + text
        mt = re.match(r"^\s*(>>.+?<<)\s*", text)
        ids = []
        if mt:
            ids.append(vocab.get(mt.group(1), UNK)); text = text[mt.end():]
        ids += [vocab.get(p, UNK) for p in sp.encode(text, out_type=str)]
        return ids + [EOS]

    def decode(ids):
        return "".join(inv.get(i, "") for i in ids if i not in (PAD, EOS)).replace("▁", " ").strip()

    prefix, banned = [PAD], PAD
else:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(d)
    tok.src_lang = m["src"]
    EOS = tok.eos_token_id
    lang_id = tok.get_lang_id(m["tgt"]) if hasattr(tok, "get_lang_id") else tok.convert_tokens_to_ids(m["tgt"])
    cfg = json.load(open(f"{d}/config.json"))

    def encode(text):
        return tok(text).input_ids

    def decode(ids):
        return tok.decode(ids, skip_special_tokens=True).strip()

    prefix, banned = [cfg["decoder_start_token_id"], lang_id], None


def translate(text):
    ids = encode(text)
    x = np.array([ids], dtype=np.int64); mask = np.ones_like(x)
    h = enc.run(None, {"input_ids": x, "attention_mask": mask})[0]
    past = {n: empty_past(n) for n in past_names}
    seq = list(prefix)
    out = []
    use_cache = False
    pos = 0  # index of the token being fed
    limit = min(256, 3 * len(ids) + 10)
    while len(out) < limit:
        feeds = {"encoder_attention_mask": mask, "input_ids": np.array([[seq[pos]]], dtype=np.int64),
                 "encoder_hidden_states": h, **past}
        if has_branch:
            feeds["use_cache_branch"] = np.array([use_cache])
        res = dict(zip(out_names, dec.run(None, feeds)))
        for n in past_names:
            if ".encoder." in n and use_cache:
                continue  # encoder K/V fixed after step 0
            past[n] = res[n.replace("past_key_values", "present")]
        use_cache = True
        pos += 1
        if pos < len(seq):
            continue  # still feeding the forced prefix (NLLB/M2M target language token)
        logits = res["logits"][0, -1]
        if banned is not None:
            logits[banned] = -np.inf
        nxt = int(logits.argmax())
        if nxt == EOS:
            break
        out.append(nxt); seq.append(nxt)
    return decode(out), len(ids), len(out)


lines = [l.rstrip("\n") for l in open(inp, encoding="utf-8") if l.strip()]
translate(lines[0])  # warm-up
with open(outp, "w", encoding="utf-8") as f:
    for line in lines:
        t = time.perf_counter()
        hyp, nin, nout = translate(line)
        ms = (time.perf_counter() - t) * 1000
        f.write(json.dumps({"src": line, "hyp": hyp, "ms": round(ms, 1), "in_tok": nin, "out_tok": nout},
                           ensure_ascii=False) + "\n")
print(key, inp, "done", len(lines))
