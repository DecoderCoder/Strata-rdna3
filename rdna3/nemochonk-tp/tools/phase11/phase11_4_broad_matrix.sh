#!/usr/bin/env bash
# Phase 11.4 broad C workloads + representative Profile A interleaved checks.
# Runs sequentially (one GPU process at a time); bench.py stops on a kernel fault.
set -euo pipefail
R=/home/decode/AI/strata-rdna3
B=$R/build-nemochonk-phase-compact
T=$R/src-nemochonk/rdna3/nemochonk-tp/tools/phase11
cd "$T"
CFG_CORE=(--config off:off:0 --config loaded0:loaded0:0 --config d2:d2:0 --config d3:d3:0 \
          --config auto5:auto5:0 --config auto5s:auto5s:0)

python3 phase11_4_bench.py --out-dir "$B/results-opt/phase11_4/bench_russian_C" \
  --workload russian --gen 128 --profile C --pairs 1 "${CFG_CORE[@]}" \
  2>&1 | tee "$B/results-opt/phase11_4/logs/bench_russian_C.log"

python3 phase11_4_bench.py --out-dir "$B/results-opt/phase11_4/bench_multi_C" \
  --workload multi --gen 128 --profile C --pairs 1 "${CFG_CORE[@]}" \
  2>&1 | tee "$B/results-opt/phase11_4/logs/bench_multi_C.log"

python3 phase11_4_bench.py --out-dir "$B/results-opt/phase11_4/bench_english256_C" \
  --workload english --gen 256 --profile C --pairs 1 "${CFG_CORE[@]}" \
  2>&1 | tee "$B/results-opt/phase11_4/logs/bench_english256_C.log"

python3 phase11_4_bench.py --out-dir "$B/results-opt/phase11_4/bench_english_A" \
  --workload english --gen 128 --profile A --pairs 3 \
  --config off:off:0 --config d2:d2:0 --config auto5:auto5:0 --config auto5s:auto5s:0 \
  2>&1 | tee "$B/results-opt/phase11_4/logs/bench_english_A.log"
