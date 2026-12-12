#!/usr/bin/env bash
# Wait for the baseline suite to finish, then run the remaining fork suites sequentially (1M full ladder).
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LADDER="4096,16384,32768,65536,131072,262144,524288,1048576"
# wait for baseline completion marke
echo "waiting for baseline suite to finish..."
for i in $(seq 1 2400); do
  if grep -q "SUITE_RC=" "$ROOT/logs/run-baseline.log" 2>/dev/null; then echo "baseline done"; break; fi
  sleep 15
done
bash "$ROOT/scripts/cleanup_servers.sh" >/dev/null 2>&1
for cfg in bench-mod-q8-1m bench-mod-bf16-1m bench-mod-f16-1m bench-jordan-1m; do
  echo "===== START $cfg ====="
  bash "$ROOT/scripts/run_suite.sh" "$cfg" "$LADDER" 3 nl,code 1048576 > "$ROOT/logs/run-$cfg.log" 2>&1
  echo "===== END $cfg rc=$? ====="
done
echo "ALL_SUITES_DONE"