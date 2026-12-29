#!/bin/sh
# Run every model (one at a time: 8 GB RAM) on FLORES + casual sets, int8 ONNX, 1 thread; then fp32 references (fp32 ONNX for the Xenova repos, else PyTorch).
# Usage: ./run_all.sh [model-key ...]   (default: all keys in models.py). Run export.py <key> for each key first.
set -e
cd "$(dirname "$0")"
PY=/opt/mt-eval/bin/python
D=/root/mt-work/data; O=/root/mt-work/out; mkdir -p $O
KEYS="$*"; [ -n "$KEYS" ] || KEYS=$($PY -c 'from models import MODELS; print(" ".join(MODELS))')
for k in $KEYS; do
  src=$($PY -c "from models import MODELS; print(MODELS['$k']['dir'].split('-')[0])")
  $PY run_onnx.py "$k" $D/flores.$src $O/$k.flores.jsonl 1
  $PY run_onnx.py "$k" $D/casual.$src $O/$k.casual.jsonl 1
done
for k in $KEYS; do
  src=$($PY -c "from models import MODELS; print(MODELS['$k']['dir'].split('-')[0])")
  [ -s $O/$k.flores.fp32.txt ] && continue
  $PY -c "from models import MODELS; exit(0 if MODELS['$k'].get('fix') else 1)" && continue  # same weights as its base
  if [ -d "$($PY -c "from models import *; print(onnx_dir(MODELS['$k']))")/fp32" ]; then
    { $PY run_onnx.py "$k" $D/flores.$src $O/$k.fp32.jsonl 4 fp32 || echo "fp32 run failed for $k (OOM?)"; } && [ -s $O/$k.fp32.jsonl ] && $PY -c "import json,sys; open(sys.argv[2],'w').write(''.join(json.loads(l)['hyp']+'\n' for l in open(sys.argv[1])))" $O/$k.fp32.jsonl $O/$k.flores.fp32.txt
  else
    $PY run_torch.py "$k" $D/flores.$src $O/$k.flores.fp32.txt || echo "fp32 reference failed for $k"
  fi
done
$PY score.py
