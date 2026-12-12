#!/usr/bin/env bash
# Master perf driver: all five fork suites sequentially (1M full ladder, 3 iters, nl+code).
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LADDER="4096,16384,32768,65536,131072,262144,524288,1048576"
for cfg in bench-baseline-q8-1m bench-mod-q8-1m bench-mod-bf16-1m bench-mod-f16-1m bench-jordan-1m; do
  echo "===== START $cfg $(date -u +%H:%M:%S) ====="
  bash "$ROOT/scripts/run_suite.sh" "$cfg" "$LADDER" 3 nl,code 1048576 > "$ROOT/logs/run-$cfg.log" 2>&1
  echo "===== END $cfg rc=$? $(date -u +%H:%M:%S) ====="
done
echo "ALL_SUITES_DONE"