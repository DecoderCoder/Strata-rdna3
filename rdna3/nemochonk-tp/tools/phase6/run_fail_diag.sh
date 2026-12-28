#!/usr/bin/env bash
# Reproduce the two rejected retrieval configurations with the frozen Phase 5 reference.
set -uo pipefail
R=/home/decode/AI/strata-rdna3
B=$R/build-nemochonk-phase-compact
T=$R/src-nemochonk/rdna3/nemochonk-tp/tools
OUT=${1:-$B/results-opt/phase6/fail_diag}
BIN=${2:-$B/results-opt/phase6/ref-phase5-4fdb3674}
unset STRATA_NC_W2_SLICED STRATA_NC_Q4_MT STRATA_NC_Q4_W8 STRATA_NC_W1_WARP_PRIVATE \
      STRATA_NC_GDP_W8 STRATA_NC_GDP_SCAN STRATA_NC_GDP_WY_MIN_T STRATA_NC_W2_WARP_PRIVATE \
      STRATA_NC_PREFILL_W2_PARTIALS STRATA_NC_PREFILL_FP16 STRATA_NC_MOE_TILE128 \
      STRATA_NC_PREFILL_FP16_INTER STRATA_NC_PREFILL_KERNEL
mkdir -p "$OUT"
echo "== chunk2048 spill20 stage10 greedy =="
python3 "$T/krater_local_probe.py" read --config chunk2048 --bin "$BIN" \
  --out-dir "$OUT/bf16_c2048_s20" --temp 0 --top-p 1.0 --gen 64 --no-spill-stats --timeout 240 --label read_c2048_s20
echo "== chunk4096 spill40 stage12 mode4 greedy =="
python3 "$T/krater_local_probe.py" read --config fastest --bin "$BIN" \
  --out-dir "$OUT/fp16_mode4" --temp 0 --top-p 1.0 --gen 64 --no-spill-stats --timeout 240 --label read_mode4 \
  --env STRATA_NC_PREFILL_KERNEL=fp16_tile128_unrounded --env STRATA_NC_MOE_TILE128_MIN_COUNT=0
echo "== hardware =="
/opt/rocm/bin/rocm-smi --showtemp --showmeminfo vram 2>/dev/null | grep -E 'Temperature|VRAM Total' || true
journalctl -k -b --no-pager | grep -Ei 'device lost from bus|GPU Recovery Failed|ring .*timeout|PCIe Bus Error' | tail -5 || true
