#!/usr/bin/env bash
# Phase 11.3 broad real-generation coverage (single fresh-process runs).
set -u
R=/home/decode/AI/strata-rdna3
B=$R/build-nemochonk-phase-compact
T=$R/src-nemochonk/rdna3/nemochonk-tp/tools
OUT=${OUT_DIR:-$B/results-opt/phase11_3/broad}
mkdir -p "$OUT"
run() { OUT_DIR="$OUT" bash "$T/phase11/phase11_3_run_one.sh" "$@"; }

# Russian and multi-turn chat: off + best candidates.
for w in russian multi; do
  run "${w}_off" off 0 "$w" 128 0
  run "${w}_d2" d2 2 "$w" 128 0 STRATA_NC_VERIFY_DIRECT=1
  run "${w}_d3" d3 3 "$w" 128 0 STRATA_NC_VERIFY_DIRECT=1
done

# Sustained English response with matched token counts.
run english256_off off 0 english 256 0
run english256_d3 d3 3 english 256 0 STRATA_NC_VERIFY_DIRECT=1

# Negative control: old grouped fallback for JSON d3.
run json_old_fallback_d3 d3 3 json 128 0 STRATA_NC_VERIFY_DIRECT=0

# Real profile A interleaved controls (3 pairs off vs d2).
cd "$T/phase11"
python3 phase11_3_bench.py --out-dir "$B/results-opt/phase11_3/bench_english_A" \
  --workload english --gen 128 --profile A --pairs 3 \
  --config off:off:0 --config d2_verify:d2:0:STRATA_NC_VERIFY_DIRECT=1

# Six frozen Krater write tasks: original temp1.0/top_p0.95/gen400/low
# reasoning, off vs d2 (speculative sampling distributional correctness; hashes
# are recorded but not required equal under sampling).
D=$B/results-opt/phase11/diagnostic
F=$T/fixtures/krater/prompts
export TEMP=1.0 TOP_P=0.95 REASONING=low
run write_r1_off off 0 "$F/write_reasoning_1.txt" 400 0
run write_r1_d2 d2 2 "$F/write_reasoning_1.txt" 400 0 STRATA_NC_VERIFY_DIRECT=1
run write_r2_off off 0 "$F/write_reasoning_2.txt" 400 0
run write_r2_d2 d2 2 "$F/write_reasoning_2.txt" 400 0 STRATA_NC_VERIFY_DIRECT=1
run write_code_off off 0 "$F/write_new_code.txt" 400 0
run write_code_d2 d2 2 "$F/write_new_code.txt" 400 0 STRATA_NC_VERIFY_DIRECT=1
run write_edit_off off 0 "$F/write_edit_a_file.txt" 400 0
run write_edit_d2 d2 2 "$F/write_edit_a_file.txt" 400 0 STRATA_NC_VERIFY_DIRECT=1
run write_json_off off 0 "$F/write_json.txt" 400 0
run write_json_d2 d2 2 "$F/write_json.txt" 400 0 STRATA_NC_VERIFY_DIRECT=1
run write_prose_off off 0 "$F/write_prose.txt" 400 0
run write_prose_d2 d2 2 "$F/write_prose.txt" 400 0 STRATA_NC_VERIFY_DIRECT=1
