#!/usr/bin/env bash
# After master suites: re-run baseline + mod-Q8 with the fixed harness (1M prompt-room fix).
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LADDER="4096,16384,32768,65536,131072,262144,524288,1048576"
echo "waiting for master suites..."
for i in $(seq 1 4800); do
  if grep -q "ALL_SUITES_DONE" "$ROOT/logs/run-all.log" 2>/dev/null; then break; fi
  sleep 20
done
for cfg in bench-baseline-q8-1m bench-mod-q8-1m; do
  echo "===== RERUN $cfg ====="
  bash "$ROOT/scripts/run_suite.sh" "$cfg" "$LADDER" 3 nl,code 1048576 > "$ROOT/logs/run-$cfg.log" 2>&1
  echo "===== RERUN END $cfg rc=$? ====="
done
echo "ALL_RERUN_DONE"