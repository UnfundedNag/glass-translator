#!/usr/bin/env python3
"""Offline check of speaker-embedding models for G2 Translator 0.4.7: who is talking?

Data: Multilingual LibriSpeech Portuguese test split (CC BY 4.0), parquet from Hugging Face
facebook/multilingual_librispeech (portuguese/test-00000-of-00001.parquet). Read speech, so real restaurant
conversation will be harder; the noisy condition mixes in babble (4 other speakers) + noise at a set SNR.

For each model:
  - enrol each speaker from ~12 s of their speech (the app's "record your voice" step), mean of normalised embeddings
  - test segments of 1.5 / 3 / 6 s from OTHER utterances, clean and noisy
  - report EER (same vs different speaker), the threshold at EER, identification accuracy (best match among enrolled),
    and ms per embedding (1 thread)

  /opt/se-eval/bin/python speaker_eval.py --data mls-pt-test.parquet --models models/*.onnx [--snr 5]
"""
import argparse, io, random, time

import numpy as np
import pyarrow.parquet as pq
import sherpa_onnx
import soundfile as sf

SR = 16000


def load(path, max_speakers):
    t = pq.read_table(path).to_pydict()
    by = {}
    for audio, spk in zip(t["audio"], t["speaker_id"]):
        x, sr = sf.read(io.BytesIO(audio["bytes"]), dtype="float32")
        assert sr == SR, sr
        by.setdefault(str(spk), []).append(x)
    spk = sorted((s for s in by if len(by[s]) >= 6), key=lambda s: -len(by[s]))[:max_speakers]
    return {s: by[s] for s in spk}


def mix(x, noise, snr_db):
    n = noise[: len(x)]
    px, pn = np.mean(x ** 2) + 1e-9, np.mean(n ** 2) + 1e-9
    return (x + n * np.sqrt(px / (pn * 10 ** (snr_db / 10)))).astype(np.float32)


def babble(pool, length, rng):
    out = np.zeros(length, np.float32)
    for _ in range(4):
        u = pool[rng.randrange(len(pool))]
        u = np.tile(u, length // len(u) + 1)[:length]
        out += u / (np.sqrt(np.mean(u ** 2)) + 1e-9)
    return out + 0.3 * np.random.default_rng(rng.randrange(1 << 30)).standard_normal(length).astype(np.float32)


def embed(ex, x):
    st = ex.create_stream()
    st.accept_waveform(SR, x)
    st.input_finished()
    e = np.array(ex.compute(st), np.float32)
    return e / (np.linalg.norm(e) + 1e-9)


def eer(same, diff):
    best = (1.0, 0.0)
    for t in np.linspace(-0.2, 1.0, 1201):
        frr = np.mean(np.array(same) < t)
        far = np.mean(np.array(diff) >= t)
        if abs(frr - far) < best[0]:
            best = (abs(frr - far), t, (frr + far) / 2)
    return best[2] * 100, best[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--speakers", type=int, default=12)
    ap.add_argument("--snr", type=float, default=5)
    ap.add_argument("--per-speaker", type=int, default=8, help="test utterances per speaker")
    a = ap.parse_args()
    rng = random.Random(1352)
    data = load(a.data, a.speakers)
    print(f"{len(data)} speakers, {sum(len(v) for v in data.values())} utterances")
    # enrolment = first utterances up to 12 s; tests = later utterances, segments from their middle
    enrol, tests = {}, []
    all_utts = [u for v in data.values() for u in v]
    for s, utts in data.items():
        buf, k = [], 0
        while sum(len(b) for b in buf) < 12 * SR and k < len(utts) - 3:
            buf.append(utts[k]); k += 1
        enrol[s] = np.concatenate(buf)[: 12 * SR]
        for u in utts[k:k + a.per_speaker]:
            for dur in (1.5, 3, 6):
                n = int(dur * SR)
                if len(u) > n + SR:
                    o = rng.randrange(0, len(u) - n)
                    seg = u[o:o + n]
                    noisy = mix(seg, babble([v for v in all_utts if v is not u], n, rng), a.snr)
                    tests.append((s, dur, seg, noisy))
    print(f"{len(tests)} test segments x clean/noisy (SNR {a.snr:g} dB babble+noise)")
    for path in a.models:
        ex = sherpa_onnx.SpeakerEmbeddingExtractor(sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=path, num_threads=1))
        name = path.rsplit("/", 1)[-1]
        prof = {}
        for s, x in enrol.items():
            # the app averages per-utterance embeddings of the enrolment speech
            es = [embed(ex, x[i:i + 4 * SR]) for i in range(0, len(x) - 2 * SR, 4 * SR)]
            m = np.mean(es, 0)
            prof[s] = m / np.linalg.norm(m)
        t0, n_emb = time.process_time(), 0
        res = {}
        for s, dur, clean, noisy in tests:
            for cond, x in (("clean", clean), ("noisy", noisy)):
                e = embed(ex, x); n_emb += 1
                sims = {p: float(e @ v) for p, v in prof.items()}
                r = res.setdefault((cond, dur), {"same": [], "diff": [], "hit": 0, "n": 0})
                r["same"].append(sims[s])
                r["diff"] += [v for p, v in sims.items() if p != s]
                r["hit"] += max(sims, key=sims.get) == s
                r["n"] += 1
        cpu = (time.process_time() - t0) * 1000 / n_emb
        print(f"\n== {name}  dim {ex.dim}  ~{cpu:.0f} ms CPU per embedding (mean over 1.5/3/6 s)")
        print("cond   dur   EER%   thr@EER  ident%  same(mean)  diff(mean)")
        for (cond, dur), r in sorted(res.items()):
            e, t = eer(r["same"], r["diff"])
            print(f"{cond:6s} {dur:4.1f}  {e:5.1f}   {t:6.3f}   {100 * r['hit'] / r['n']:5.1f}   {np.mean(r['same']):6.3f}      {np.mean(r['diff']):6.3f}")


if __name__ == "__main__":
    main()
