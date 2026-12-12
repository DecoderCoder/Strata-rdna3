#!/usr/bin/env bash
set -u
ROOT=/home/decode/AI/strata-rdna3-dev
# kill old drivers + suites + serves
pkill -9 -f run_remaining.sh 2>/dev/null
pkill -9 -f run_correctness.sh 2>/dev/null
pkill -9 -f run_all_suites.sh 2>/dev/null
pkill -9 -f bench_suite.py 2>/dev/null
pkill -9 -f serve.server 2>/dev/null
pkill -9 -f "$ROOT/build/strata" 2>/dev/null
pkill -9 -f "/home/decode/AI/strata-rdna3/build/strata" 2>/dev/null
pkill -9 -f "/home/decode/AI/strata-jordan/strata-qwen4/build-rdna3/strata" 2>/dev/null
sleep 3
rm -f "$ROOT"/logs/ready-*.json "$ROOT"/logs/suite-*.json
sed -i 's/\r$//' "$ROOT/scripts/run_all_suites.sh" "$ROOT/scripts/run_correctness.sh"
nohup bash "$ROOT/scripts/run_all_suites.sh" > "$ROOT/logs/run-all.log" 2>&1 &
echo "master pid $!"
nohup bash "$ROOT/scripts/run_correctness.sh" > "$ROOT/logs/run-correctness.log" 2>&1 &
echo "correctness pid $!"