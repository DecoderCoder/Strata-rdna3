#!/usr/bin/env bash
# Reproduce frozen Phase 8 references A/B/C on the actual Phase 8 binary.
set -euo pipefail
R=/home/decode/AI/strata-rdna3
B=$R/build-nemochonk-phase-compact
T=$R/src-nemochonk/rdna3/nemochonk-tp/tools/phase9
OUT=${1:-$B/results-opt/phase9/bench_baseline}
PAIRS=${PAIRS:-3}
CHUNK=${CHUNK:-8192}
SPILL=${SPILL:-46}
STAGE=${STAGE:-16}
mkdir -p "$OUT"
python3 "$T/bench_phase9.py" --pairs "$PAIRS" --chunk "$CHUNK" --spill "$SPILL" \
  --stage "$STAGE" --gen 256 --ctx 32768 --reasoning high --temp 0 --out-dir "$OUT"
