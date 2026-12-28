#!/usr/bin/env bash
# Host scheduling profile: CPU reference plan vs GPU-resident plan, same config.
set -uo pipefail
R=/home/decode/AI/strata-rdna3
B=$R/build-nemochonk-phase-compact
T=$R/src-nemochonk/rdna3/nemochonk-tp/tools
PY=${PY:-/home/decode/AI/.venv-strata/bin/python3}
OUT=$B/results-opt/phase6
BIN=$B/strata-nemochonk-pr
run() {
  local tag=$1 plan=$2
  echo "=== $tag $(date -u +%FT%TZ) ==="
  "$PY" "$T/krater_local_probe.py" read --config fastest --bin "$BIN" \
    --out-dir "$OUT/$tag" --temp 0 --top-p 1.0 --gen 64 --no-spill-stats \
    --timeout 240 --label read --env STRATA_NC_GPU_PLAN="$plan" --env STRATA_NC_PLAN_PROFILE=1
}
run profile_cpu_plan 0
run profile_gpu_plan 1
echo "=== hardware ==="
/opt/rocm/bin/rocm-smi --showtemp --showmeminfo vram 2>/dev/null | grep -E 'Temperature|VRAM Total' || true
journalctl -k -b --no-pager | grep -Ei 'device lost from bus|GPU Recovery Failed|ring .*timeout|PCIe Bus Error' | tail -5 || true
