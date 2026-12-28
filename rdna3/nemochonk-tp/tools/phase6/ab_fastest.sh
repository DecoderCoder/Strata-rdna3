#!/usr/bin/env bash
# Alternating A/B: frozen Phase 5 reference vs Phase 6 candidate on Hamburg
# chunk4096/spill40/stage12, greedy gen64, BF16, no profiler, no spill stats.
set -uo pipefail
R=/home/decode/AI/strata-rdna3
B=$R/build-nemochonk-phase-compact
T=$R/src-nemochonk/rdna3/nemochonk-tp/tools
OUT=${1:-$B/results-opt/phase6/ab_fastest}
REF=$B/results-opt/phase6/ref-phase5-4fdb3674
CAND=${CAND:-$B/strata-nemochonk-pr}
PAIRS=${PAIRS:-3}
PY=${PY:-/home/decode/AI/.venv-strata/bin/python3}
CAND_ENV=${CAND_ENV:-"STRATA_NC_GPU_PLAN=1"}
mkdir -p "$OUT"
unset STRATA_NC_GPU_PLAN STRATA_NC_ADAPTIVE_DISPATCH STRATA_NC_PREFILL_STAGE_CACHE \
      STRATA_NC_PLAN_PROFILE STRATA_NC_PREFILL_KERNEL STRATA_NC_MOE_TILE128_MIN_COUNT \
      STRATA_NC_PREFILL_FP16 STRATA_NC_MOE_TILE128 STRATA_NC_PREFILL_FP16_INTER
run_one() {
  local tag=$1
  local bin=$2
  local extra=$3
  local out="$OUT/$tag"
  local args=()
  if [ -n "$extra" ]; then args+=(--env "$extra"); fi
  echo "=== $tag $(date -u +%FT%TZ) ==="
  "$PY" "$T/krater_local_probe.py" read --config fastest --bin "$bin" \
    --out-dir "$out" --temp 0 --top-p 1.0 --gen 64 --no-spill-stats \
    --timeout 240 --label read "${args[@]}"
}
for p in $(seq 1 "$PAIRS"); do
  if [ $((p % 2)) -eq 1 ]; then
    run_one "pair${p}_ref"  "$REF"  "" "$OUT"
    run_one "pair${p}_cand" "$CAND" "$CAND_ENV" "$OUT"
  else
    run_one "pair${p}_cand" "$CAND" "$CAND_ENV" "$OUT"
    run_one "pair${p}_ref"  "$REF"  "" "$OUT"
  fi
done
echo "=== hardware ==="
/opt/rocm/bin/rocm-smi --showtemp --showmeminfo vram 2>/dev/null | grep -E 'Temperature|VRAM Total' || true
journalctl -k -b --no-pager | grep -Ei 'device lost from bus|GPU Recovery Failed|ring .*timeout|PCIe Bus Error' | tail -5 || true
df -h / | tail -1
