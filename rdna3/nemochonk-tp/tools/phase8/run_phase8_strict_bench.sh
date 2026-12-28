#!/usr/bin/env bash
# Alternating A/B/C Hamburg strict benchmark: Phase 7 scalar (A), Phase 7 WMMA (B),
# and the current Phase 8 candidate.  All output must complete reasoning and match
# 34236 in the final post-[/THINK] response; maximum gen is 256 tokens.
set -euo pipefail
R=/home/decode/AI/strata-rdna3
B=$R/build-nemochonk-phase-compact
T=$R/src-nemochonk/rdna3/nemochonk-tp/tools/phase7
OUT=${1:-$B/results-opt/phase8/bench_strict}
PAIRS=${PAIRS:-3}
CHUNK=${CHUNK:-8192}
SPILL=${SPILL:-46}
STAGE=${STAGE:-16}
# Optional candidate environment overrides, e.g. CAND_ENV="STRATA_NC_W2_COL=1".
EXTRA=()
if [ -n "${CAND_ENV:-}" ]; then
  for item in $CAND_ENV; do EXTRA+=(--cand-env "$item"); done
fi
cd "$B"
python3 "$T/test_bench_phase7.py"
/home/decode/AI/.venv-strata/bin/python3 "$T/bench_phase7.py" \
  --pairs "$PAIRS" --include-ref-b --gen 256 --ctx 32768 \
  --chunk "$CHUNK" --spill "$SPILL" --stage "$STAGE" \
  --reasoning high --wmma-attn 1 "${EXTRA[@]}" --out-dir "$OUT"
