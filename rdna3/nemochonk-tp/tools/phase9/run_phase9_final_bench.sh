#!/usr/bin/env bash
# Final Phase 9 benchmark matrix on the final unprofiled binary.
set -euo pipefail
R=/home/decode/AI/strata-rdna3
B=$R/build-nemochonk-phase-compact
T=$R/src-nemochonk/rdna3/nemochonk-tp/tools/phase9
BIN=${BIN:-$B/strata-nemochonk-pr}
export LD_LIBRARY_PATH=/opt/rocm/core-10.2/lib:/opt/rocm/lib
OUT=$B/results-opt/phase9
mkdir -p "$OUT"

python3 "$T/bench_phase9.py" --bin "$BIN" --variants ABC --pairs 3 \
  --chunk 8192 --spill 46 --stage 16 --gen 256 --ctx 32768 \
  --reasoning high --temp 0 --out-dir "$OUT/final_abc"
python3 "$T/bench_phase9.py" --bin "$BIN" --variants CF --pairs 3 \
  --chunk 8192 --spill 46 --stage 16 --gen 256 --ctx 32768 \
  --reasoning high --temp 0 --out-dir "$OUT/final_cf"
python3 "$T/bench_decode_phase9.py" --bin "$BIN" --out-dir "$OUT/final_decode_c" \
  --variants C --pairs 3 --gen 64 256 1024 --chunk 192 --ctx 8192
python3 "$T/bench_decode_phase9.py" --bin "$BIN" --out-dir "$OUT/final_decode_a" \
  --variants A --pairs 1 --gen 256 1024 --chunk 192 --ctx 8192
python3 "$T/bench_decode_phase9.py" --bin "$BIN" --out-dir "$OUT/final_decode_b" \
  --variants B --pairs 1 --gen 256 1024 --chunk 192 --ctx 8192
echo FINAL_BENCH_DONE
