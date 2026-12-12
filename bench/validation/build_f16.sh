#!/usr/bin/env bash
set -eu
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export STRATA_GGUF_PY=/home/decode/AI/strata-rdna3/build/_deps/strata_llamacpp-src/gguf-py
PY=/home/decode/AI/strata-rdna3/.venv/bin/python
M=/home/decode/AI/models/Qwen4-35B-A3B-abliterated/UD-Q8_K_XL
SHARD1="$M/Qwen4-35B-A3B-abliterated-UD-Q8_K_XL-00001-of-00002.gguf"
echo "disk before:"; df -h / | tail -1
mkdir -p data/models-dev
"$PY" src/tools/convert_trunk_f16.py data/models-dev/qwen4-bf16-trunk40-noexperts.gguf data/models-dev/qwen4-f16-trunk40-noexperts.gguf
ln -sfn "$SHARD1" data/models/Qwen4-35B-A3B-abliterated-UD-Q8_K_XL-00001-of-00002.gguf
"$PY" src/tools/iq_pack.py --gguf data/models-dev/qwen4-f16-trunk40-noexperts.gguf --experts-gguf "$SHARD1" --dense-f16 --out data/packs/Q8X-F16
echo "disk after:"; df -h / | tail -1
ls -la data/packs/Q8X-F16/
head -2 data/packs/Q8X-F16/native_experts.txt