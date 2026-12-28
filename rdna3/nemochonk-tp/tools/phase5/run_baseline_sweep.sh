#!/usr/bin/env bash
# Pre-change long-prompt baseline sweep on the frozen Phase 4 binary.
set -euo pipefail
ROOT=/home/decode/AI/strata-rdna3
BUILD=$ROOT/build-nemochonk-phase-compact
PY=$ROOT/.venv/bin/python
TOOL=$ROOT/src-nemochonk/rdna3/nemochonk-tp/tools/krater_local_probe.py
BIN=$BUILD/results-opt/phase5/ref-fdce685c
OUT=${1:-$BUILD/results-opt/phase5/baseline_sweep}
CONFIGS=${2:-original,chunk1024,chunk2048,chunk4096,chunk8192,chunk16384}
"$PY" "$TOOL" read --configs "$CONFIGS" --bin "$BIN" --out-dir "$OUT"
