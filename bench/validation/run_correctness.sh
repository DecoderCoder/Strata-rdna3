#!/usr/bin/env bash
# After perf suites: run correctness suite per fork (greedy outputs for cross-fork comparison, needle,
# multi-turn, tool calling, reasoning). Starts each serve, runs correctness.py, stops.
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export LD_LIBRARY_PATH=/opt/rocm/lib
echo "waiting for perf suites to finish..."
for i in $(seq 1 4800); do
  if grep -q "ALL_SUITES_DONE" "$ROOT/logs/run-remaining.log" 2>/dev/null; then echo "perf done"; break; fi
  sleep 20
done
bash "$ROOT/scripts/cleanup_servers.sh" >/dev/null 2>&1
for cfg in bench-baseline-q8-512k bench-mod-q8-512k bench-mod-bf16-512k bench-mod-f16-512k bench-jordan-512k; do
  echo "===== CORRECTNESS $cfg ====="
  bash "$ROOT/scripts/serve_stop.sh" "$cfg" >/dev/null 2>&1
  rm -f "$ROOT/logs/ready-$cfg.json"
  bash "$ROOT/scripts/serve_start.sh" "$cfg" 8099
  python3 "$ROOT/scripts/correctness.py" --tag "$cfg" --needle-tokens 20000 --out "$ROOT/logs/correctness-$cfg.json"
  echo "===== END $cfg rc=$? ====="
  bash "$ROOT/scripts/serve_stop.sh" "$cfg" >/dev/null 2>&1
done
echo "ALL_CORRECTNESS_DONE"