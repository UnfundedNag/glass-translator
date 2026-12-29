"""Reference greedy decoder for Marian ONNX exports: Xenova Opus-MT and our tc-bible-big exports (0.4.8).
Writes golden.json for the Kotlin tests. Model dirs: /root/mt-models/<key> (encoder_model_quantized.onnx,
decoder_model_merged_quantized.onnx, source.spm, vocab.json). pad/eos ids come from vocab.json and the empty KV-cache
shape from the decoder inputs (opus-mt 8 heads, tc-big 16)."""
import json, sys, time
import numpy as np, onnxruntime as ort
import re
import sentencepiece as spm

def load(d):
    so = ort.SessionOptions(); so.intra_op_num_threads = 4; so.inter_op_num_threads = 1
    enc = ort.InferenceSession(f"{d}/encoder_model_quantized.onnx", so, providers=["CPUExecutionProvider"])
    dec = ort.InferenceSession(f"{d}/decoder_model_merged_quantized.onnx", so, providers=["CPUExecutionProvider"])
    tok = (spm.SentencePieceProcessor(model_file=f"{d}/source.spm"), json.load(open(f"{d}/vocab.json")))
    return enc, dec, tok

def encode(tok, text):
    # = transformers MarianTokenizer: split a leading >>lang<< tag, spm-encode the rest, map pieces via vocab.json, + </s>
    sp, vocab = tok
    m = re.match(r"^\s*(>>.+?<<)\s*", text)
    ids = []
    if m:
        ids.append(vocab[m.group(1)]); text = text[m.end():]
    ids += [vocab.get(p, vocab["<unk>"]) for p in sp.encode(text, out_type=str)]
    return ids + [vocab["</s>"]]

def decode(tok, ids):
    inv = {v: k for k, v in tok[1].items()}
    skip = (tok[1]["</s>"], tok[1]["<pad>"])
    out, buf = [], bytearray()
    for i in ids:
        if i in skip: continue
        p = inv[i]
        m = re.fullmatch(r"<0x([0-9A-F]{2})>", p)
        if m: buf.append(int(m.group(1), 16)); continue
        if buf: out.append(buf.decode("utf-8", "replace")); buf = bytearray()
        out.append(p)
    if buf: out.append(buf.decode("utf-8", "replace"))
    return "".join(out).replace("\u2581", " ").strip()   # <0xHH> byte pieces (tc-bible byte fallback) -> UTF-8

def translate(m, text, max_new=256):
    enc, dec, tok = m
    ids = encode(tok, text)
    x = np.array([ids], dtype=np.int64); mask = np.ones_like(x)
    h = enc.run(None, {"input_ids": x, "attention_mask": mask})[0]
    names = [i.name for i in dec.get_inputs() if i.name.startswith("past_key_values")]
    shape = {i.name: i.shape for i in dec.get_inputs()}
    past = {n: np.zeros((1, shape[n][1], 0, shape[n][3]), dtype=np.float32) for n in names}
    pad, eos = tok[1]["<pad>"], tok[1]["</s>"]
    out, cur, use_cache = [], pad, False
    for step in range(min(max_new, 3 * len(ids) + 10)):
        feeds = {"encoder_attention_mask": mask, "input_ids": np.array([[cur]], dtype=np.int64),
                 "encoder_hidden_states": h, "use_cache_branch": np.array([use_cache]), **past}
        res = dec.run(None, feeds)
        logits = res[0][0, -1]; logits[pad] = -np.inf
        cur = int(logits.argmax())
        if cur == eos: break
        out.append(cur)
        outs = {o.name: v for o, v in zip(dec.get_outputs(), res)}
        for n in names:
            pn = n.replace("past_key_values", "present")
            if ".encoder." in n and use_cache: continue   # encoder K/V fixed after step 0
            past[n] = outs[pn]
        use_cache = True
    return ids, out, decode(tok, out)

if __name__ == "__main__":
    cases = {
      "en-romance": [">>pt_br<< Where is the nearest pharmacy?", ">>pt_br<< I would like a coffee with milk, please.",
                     ">>pt_br<< My wife and I are visiting her family next week.", ">>pt_br<< Thanks!",
                     ">>pt_br<< Can you speak more slowly? I am still learning Portuguese.", ">>pt_br<< Can you speak more slowly?", ">>pt_br<< I am still learning Portuguese."],
      "romance-en": ["Onde fica a farmácia mais próxima?", "Eu gostaria de um café com leite, por favor.",
                     "Você pode falar mais devagar?", "Obrigado!", "A gente vai na casa da minha sogra amanhã de manhã."],
    }
    en_pt = [x.replace(">>pt_br<< ", ">>por<< ") for x in cases["en-romance"]]
    cases["en-romance-fixed"] = cases["en-romance"]   # 0.4.8 "Fast": same model, sped-up decoder -> same ids
    cases["romance-en-fixed"] = cases["romance-en"]
    cases["tcbible-5-itc"] = en_pt                    # 0.4.8 "Better" en->pt
    cases["tcbible-roa-en"] = cases["romance-en"] + [  # 0.4.8 "Better" pt->en; capitals with no piece -> byte pieces
        "Ô, passa o sal aí, por favor.", "ÔNIBUS ATRASADO DE NOVO, NÃO ACREDITO.", "Ótimo, então a gente se vê às oito."]
    cases["tcbible-5-itc"] = cases["tcbible-5-itc"] + [
        ">>por<< ATTENTION: THE PHARMACY IS CLOSED UNTIL TOMORROW.", ">>por<< Information about the bus to São Paulo.",
        ">>por<< Great!", ">>por<< Bus to the airport?"]  # output "Ótimo!" / "Ônibus..." = byte pieces
    golden = {}
    for d, sents in cases.items():
        m = load(f"/root/mt-models/{d}")
        golden[d] = []
        for s in sents:
            t0 = time.perf_counter(); ids, out, text = translate(m, s); ms = (time.perf_counter() - t0) * 1000
            golden[d].append({"src": s, "src_ids": ids, "out_ids": out, "text": text})
            print(f"{d}: {s!r} -> {text!r}  ({ms:.0f} ms, {len(ids)}->{len(out)} tokens)")
    json.dump(golden, open("/root/mt-ref/golden.json", "w"), ensure_ascii=False, indent=1)
