#!/usr/bin/env bash
# After perf suites: run correctness suite per fork (greedy outputs for cross-fork comparison, needle,
# multi-turn, tool calling, reasoning). Starts each serve, runs correctness.py, stops.
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export LD_LIBRARY_PATH=/opt/rocm/lib
echo "waiting for perf suites to finish..."
for i in $(seq 1 6000); do
  if grep -q "ALL_RERUN_DONE" "$ROOT/logs/run-rerun.log" 2>/dev/null; then echo "perf done"; break; fi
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
# vision test (vision-enabled modified Q8 config)
python3 "$ROOT/scripts/make_vision_config.py"
echo "===== VISION bench-mod-q8-vision ====="
bash "$ROOT/scripts/serve_stop.sh" bench-mod-q8-vision >/dev/null 2>&1
rm -f "$ROOT/logs/ready-bench-mod-q8-vision.json"
bash "$ROOT/scripts/serve_start.sh" bench-mod-q8-vision 8099
python3 "$ROOT/scripts/vision_test.py" --tag bench-mod-q8-vision --out "$ROOT/logs/vision-bench-mod-q8-vision.json"
bash "$ROOT/scripts/serve_stop.sh" bench-mod-q8-vision >/dev/null 2>&1
# conversation-cache restoration (modified Q8)
echo "===== CACHE-RESTORE bench-mod-q8-512k ====="
bash "$ROOT/scripts/serve_stop.sh" bench-mod-q8-512k >/dev/null 2>&1
rm -f "$ROOT/logs/ready-bench-mod-q8-512k.json"
bash "$ROOT/scripts/serve_start.sh" bench-mod-q8-512k 8099
python3 "$ROOT/scripts/cache_restore.py" --tag bench-mod-q8-512k --out "$ROOT/logs/cacherestore-bench-mod-q8-512k.json"
bash "$ROOT/scripts/serve_stop.sh" bench-mod-q8-512k >/dev/null 2>&1
echo "ALL_CORRECTNESS_DONE"