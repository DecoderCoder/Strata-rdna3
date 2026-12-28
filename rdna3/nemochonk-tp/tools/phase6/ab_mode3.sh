#!/usr/bin/env bash
# Alternating A/B for experimental FP16 tile128 mode3 on Hamburg.
set -uo pipefail
R=/home/decode/AI/strata-rdna3
B=$R/build-nemochonk-phase-compact
T=$R/src-nemochonk/rdna3/nemochonk-tp/tools
OUT=${1:-$B/results-opt/phase6/ab_mode3}
REF=$B/results-opt/phase6/ref-phase5-4fdb3674
CAND=${CAND:-$B/strata-nemochonk-pr}
PAIRS=${PAIRS:-2}
PY=${PY:-/home/decode/AI/.venv-strata/bin/python3}
mkdir -p "$OUT"
unset STRATA_NC_GPU_PLAN STRATA_NC_ADAPTIVE_DISPATCH STRATA_NC_PREFILL_STAGE_CACHE \
      STRATA_NC_PLAN_PROFILE STRATA_NC_PREFILL_KERNEL STRATA_NC_MOE_TILE128_MIN_COUNT
run_one() {
  local tag=$1
  local bin=$2
  local cand=$3
  local out="$OUT/$tag"
  local args=(--env STRATA_NC_PREFILL_KERNEL=fp16_tile128)
  if [ "$cand" = 1 ]; then
    args+=(--env STRATA_NC_GPU_PLAN=1)
  fi
  echo "=== $tag $(date -u +%FT%TZ) ==="
  "$PY" "$T/krater_local_probe.py" read --config fastest --bin "$bin" \
    --out-dir "$out" --temp 0 --top-p 1.0 --gen 64 --no-spill-stats \
    --timeout 240 --label read "${args[@]}"
}
for p in $(seq 1 "$PAIRS"); do
  if [ $((p % 2)) -eq 1 ]; then
    run_one "pair${p}_ref" "$REF" 0
    run_one "pair${p}_cand" "$CAND" 1
  else
    run_one "pair${p}_cand" "$CAND" 1
    run_one "pair${p}_ref" "$REF" 0
  fi
done
/opt/rocm/bin/rocm-smi --showtemp --showmeminfo vram 2>/dev/null | grep -E 'Temperature|VRAM Total' || true
