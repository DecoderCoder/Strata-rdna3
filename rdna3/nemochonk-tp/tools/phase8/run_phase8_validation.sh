#!/usr/bin/env bash
# Phase 8 regression gate: all CTest tests, then one strict benchmark pair.
set -euo pipefail
R=/home/decode/AI/strata-rdna3
B=$R/build-nemochonk-phase-compact
T=$R/src-nemochonk/rdna3/nemochonk-tp/tools
export LD_LIBRARY_PATH=/opt/rocm/core-10.2/lib:/opt/rocm/lib:${LD_LIBRARY_PATH:-}
export HIP_VISIBLE_DEVICES=0,1 GPU_MAX_HW_QUEUES=8
cd "$B"
ctest --output-on-failure | tee /tmp/phase8/ctest.log
python3 "$T/phase7/test_bench_phase7.py"
./nc_w2_col_test | tee /tmp/phase8/w2_col_test.log
./nc_dense_q4_bench --check | tee /tmp/phase8/dense_q4_check.log
PAIRS=1 bash "$T/phase8/run_phase8_strict_bench.sh" \
  "$B/results-opt/phase8/validation_smoke"
