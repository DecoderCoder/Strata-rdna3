#!/usr/bin/env bash
# Collect final GPU-plan latency, routing distributions and transfer volume.
set -uo pipefail
R=/home/decode/AI/strata-rdna3
B=$R/build-nemochonk-phase-compact
T=$R/src-nemochonk/rdna3/nemochonk-tp/tools
OUT=$B/results-opt/phase6
PY=${PY:-/home/decode/AI/.venv-strata/bin/python3}
REF=$OUT/ref-phase5-4fdb3674
CAND=$B/strata-nemochonk-pr
ROUTE=$OUT/route_stats_fastest.csv
rm -f "$ROUTE"
echo "=== GPU plan profile + route stats + spill stats ==="
"$PY" "$T/krater_local_probe.py" read --config fastest --bin "$CAND" \
  --out-dir "$OUT/final_profile_stats" --temp 0 --top-p 1.0 --gen 64 \
  --spill-stats --spill-stats-every 1 --timeout 240 --label read \
  --env STRATA_NC_GPU_PLAN=1 --env STRATA_NC_PLAN_PROFILE=1 \
  --env STRATA_NC_ROUTE_STATS_PATH="$ROUTE"
echo "=== frozen Phase5 baseline spill stats (no prefill cache) ==="
"$PY" "$T/krater_local_probe.py" read --config fastest --bin "$REF" \
  --out-dir "$OUT/final_transfer_ref" --temp 0 --top-p 1.0 --gen 64 \
  --spill-stats --spill-stats-every 1 --timeout 240 --label read
echo "=== Phase6 GPU plan with stage cache disabled ==="
"$PY" "$T/krater_local_probe.py" read --config fastest --bin "$CAND" \
  --out-dir "$OUT/final_transfer_nocache" --temp 0 --top-p 1.0 --gen 64 \
  --spill-stats --spill-stats-every 1 --timeout 240 --label read \
  --env STRATA_NC_GPU_PLAN=1 --env STRATA_NC_PREFILL_STAGE_CACHE=0
echo "=== hardware ==="
/opt/rocm/bin/rocm-smi --showtemp --showmeminfo vram 2>/dev/null | grep -E 'Temperature|VRAM Total' || true
journalctl -k -b --no-pager | grep -Ei 'device lost from bus|GPU Recovery Failed|ring .*timeout|PCIe Bus Error' | tail -5 || true
