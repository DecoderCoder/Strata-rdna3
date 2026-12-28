#!/usr/bin/env bash
# Reproduce Phase 8 Dense Q4 bitwise check, actual-shape prefill benchmark,
# T=1 decode achieved-bandwidth report and read-only memory bandwidth ceiling.
set -euo pipefail
R=/home/decode/AI/strata-rdna3
B=$R/build-nemochonk-phase-compact
OUT=${1:-$B/results-opt/phase8/dense_q4}
export LD_LIBRARY_PATH=/opt/rocm/core-10.2/lib:/opt/rocm/lib:${LD_LIBRARY_PATH:-}
mkdir -p "$OUT"
cd "$B"
ninja nc_dense_q4_bench nc_w2_col_test >/dev/null
./nc_w2_col_test | tee "$OUT/w2_col_test.log"
./nc_dense_q4_bench --check | tee "$OUT/dense_q4_check.log"
for m in 4096 8192 1024 256; do
  extra=""
  if [ "$m" = "4096" ]; then extra="--decode"; fi
  ./nc_dense_q4_bench --m "$m" --iters 12 $extra --json "$OUT/bench_m${m}.json" \
    > "$OUT/bench_m${m}.log"
  echo "finished M=$m -> $OUT/bench_m${m}.json"
done
