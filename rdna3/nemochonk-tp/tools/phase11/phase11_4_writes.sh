#!/usr/bin/env bash
# Complete all six original Krater 400-token write tasks (temp=1.0, top_p=0.95,
# reasoning=low), sampled settings kept separate from matched greedy diagnostics.
# Modes: unloaded off, fixed direct d2, combined auto (depth cap 5 + suffix).
set -u
R=/home/decode/AI/strata-rdna3
B=$R/build-nemochonk-phase-compact
T=$R/src-nemochonk/rdna3/nemochonk-tp/tools
F=$T/fixtures/krater/prompts
OUT=${OUT_DIR:-$B/results-opt/phase11_4/writes}
PAIRS=${PAIRS:-1}
SEED=${SEED:-42}
mkdir -p "$OUT"
for task in write_reasoning_1 write_reasoning_2 write_new_code write_edit_a_file write_json write_prose; do
  python3 "$T/phase11/phase11_4_bench.py" \
    --out-dir "$OUT/${task}_seed${SEED}" \
    --prompt-file "$F/${task}.txt" --prompt-label "$task" \
    --gen 400 --profile C --reasoning low --temp 1.0 --top-p 0.95 --min-p 0.005 \
    --seed "$SEED" --pairs "$PAIRS" \
    --config off:off:0 --config d2:d2:0 --config auto5s:auto5s:0
done
