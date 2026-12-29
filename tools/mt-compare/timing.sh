#!/bin/sh
# Speed only, robust to noisy neighbours on the shared host: the timing set (casual + first 30 FLORES sentences) is run
# for every model in 3 interleaved rounds at 1 thread (score.py takes the fastest round per model) + 1 round at 4 threads.
set -e
cd "$(dirname "$0")"
PY=/opt/mt-eval/bin/python
D=/root/mt-work/data; T=/root/mt-work/out/timing; mkdir -p $T
for l in pt en; do { cat $D/casual.$l; head -30 $D/flores.$l; } > $T/set.$l; done
KEYS="$*"; [ -n "$KEYS" ] || KEYS=$($PY -c 'from models import MODELS; print(" ".join(MODELS))')
for r in 1 2 3 t4; do
  th=1; [ $r = t4 ] && th=4
  for k in $KEYS; do
    src=$($PY -c "from models import MODELS; print(MODELS['$k']['dir'].split('-')[0])")
    $PY run_onnx.py "$k" $T/set.$src $T/$k.r$r.jsonl $th
  done
done
