#!/usr/bin/env bash
echo "=== driver processes ==="
ps -eo pid,args | grep -E "run_remaining|run_correctness|bench_suite|serve.server" | grep -v grep
echo "=== baseline tail ==="
tail -3 /home/decode/AI/strata-rdna3-dev/logs/run-baseline.log 2>/dev/null
echo "=== remaining tail ==="
tail -3 /home/decode/AI/strata-rdna3-dev/logs/run-remaining.log 2>/dev/null
echo "=== correctness tail ==="
tail -3 /home/decode/AI/strata-rdna3-dev/logs/run-correctness.log 2>/dev/null
echo "=== suite jsons ==="
ls -la /home/decode/AI/strata-rdna3-dev/logs/suite-*.json 2>/dev/null