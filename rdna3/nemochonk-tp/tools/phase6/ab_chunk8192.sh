#!/usr/bin/env bash
# One alternating pair for Hamburg chunk8192/spill46/stage16.
set -uo pipefail
R=/home/decode/AI/strata-rdna3
B=$R/build-nemochonk-phase-compact
T=$R/src-nemochonk/rdna3/nemochonk-tp/tools
OUT=${1:-$B/results-opt/phase6/ab_chunk8192}
REF=$B/results-opt/phase6/ref-phase5-4fdb3674
CAND=${CAND:-$B/strata-nemochonk-pr}
PY=${PY:-/home/decode/AI/.venv-strata/bin/python3}
mkdir -p "$OUT"
unset STRATA_NC_GPU_PLAN STRATA_NC_ADAPTIVE_DISPATCH STRATA_NC_PREFILL_STAGE_CACHE \
      STRATA_NC_PLAN_PROFILE STRATA_NC_PREFILL_KERNEL STRATA_NC_MOE_TILE128_MIN_COUNT
run_one() {
  local tag=$1 bin=$2 extra=$3 out="$OUT/$1"
  local args=()
  if [ -n "$extra" ]; then args+=(--env "$extra"); fi
  echo "=== $tag $(date -u +%FT%TZ) ==="
  "$PY" "$T/krater_local_probe.py" read --config chunk8192 --bin "$bin" \
    --out-dir "$out" --temp 0 --top-p 1.0 --gen 64 --no-spill-stats \
    --timeout 240 --label read "${args[@]}"
}
run_one ref "$REF" ""
run_one cand "$CAND" "STRATA_NC_GPU_PLAN=1"
