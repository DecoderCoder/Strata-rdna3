#!/usr/bin/env bash
# Capture bounded rocprofv3 traces for the frozen Hamburg prompt and 28,650 synthetic prompt.
# The fastest baseline is expected to be chunk16384; if a different preset is
# selected later, the explicit chunk16384 trace is captured as well.
set -euo pipefail
ROOT=/home/decode/AI/strata-rdna3
BUILD=$ROOT/build-nemochonk-phase-compact
PY=$ROOT/.venv/bin/python
TOOL=$ROOT/src-nemochonk/rdna3/nemochonk-tp/tools/phase5/profile_long_prompt.py
OUT=${1:-$BUILD/results-opt/phase5/profiles}
BIN=${2:-$BUILD/results-opt/phase5/ref-fdce685c}
FASTEST=${3:-fastest}
"$PY" "$TOOL" hamburg --config original --bin "$BIN" --out-dir "$OUT"
"$PY" "$TOOL" hamburg --config "$FASTEST" --bin "$BIN" --out-dir "$OUT"
if [ "$FASTEST" != "chunk16384" ]; then
  "$PY" "$TOOL" hamburg --config chunk16384 --bin "$BIN" --out-dir "$OUT"
fi
"$PY" "$TOOL" synthetic28650 --config chunk16384 --bin "$BIN" --out-dir "$OUT"
