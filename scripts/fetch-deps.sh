#!/bin/sh
# Native deps not kept in git (too big). Pinned + SHA-256 verified; re-run after a fresh clone.
set -eu
cd "$(dirname "$0")/../app/libs" 2>/dev/null || { mkdir -p "$(dirname "$0")/../app/libs"; cd "$(dirname "$0")/../app/libs"; }
f=sherpa-onnx-static-link-onnxruntime-2.0.4.aar
sha=0a8a733aeec4da28f0a22375606ee1c7d8b9c7125babd707a9a0d4e3a3975087
[ -f "$f" ] || curl -sSfLo "$f" "https://github.com/k2-fsa/sherpa-onnx/releases/download/v2.0.4/$f"
echo "$sha  $f" | sha256sum -c -
