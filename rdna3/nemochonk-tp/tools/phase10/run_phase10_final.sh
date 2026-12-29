#!/usr/bin/env bash
# Phase 10 final reproducible benchmark orchestration (server paths, MTP off).
# Long runs; run sequentially so no GPU benchmarks compete. Production services
# must remain stopped. Results are stored under build-.../results-opt/phase10.
set -euo pipefail
R=/home/decode/AI/strata-rdna3
B=$R/build-nemochonk-phase-compact
T=$R/src-nemochonk/rdna3/nemochonk-tp/tools/phase10
PY=/home/decode/AI/.venv-strata/bin/python3
BIN=$B/strata-nemochonk-pr
OUT=$B/results-opt/phase10
EPROF=$R/src-nemochonk/rdna3/nemochonk-tp/tools/nemochonk.eprof.mixed
PROMPT=$R/src-nemochonk/rdna3/nemochonk-tp/tools/fixtures/krater/prompts/hamburg_prompt.txt

# 1) Long-context teacher-forced captures (8K/16K/24K/32K; 89 checkpoints)
bash "$T/run_longctx_captures.sh"

# 2) Hamburg strict high-reasoning matrix: A/C x BF16/Q8_0, 3 alternating pairs
python3 "$T/bench_phase10.py" --mode hamburg \
  --config p10_A_bf16:A:bf16:$BIN --config p10_C_bf16:C:bf16:$BIN \
  --config p10_A_q8:A:q8_0:$BIN --config p10_C_q8:C:q8_0:$BIN \
  --pairs 3 --gen 256 --out-dir "$OUT/final_hamburg" \
  --chunk 8192 --spill 46 --stage 16 --reasoning high --temp 0

# 3) Raw decode: C BF16 3 pairs x 64/256/1024; other configs one pair
python3 "$T/bench_phase10.py" --mode raw --config p10_C_bf16:C:bf16:$BIN \
  --pairs 3 --gen 64 256 1024 --out-dir "$OUT/final_raw_c_bf16" \
  --chunk 192 --stage 20 > "$OUT/final_raw_c_bf16.log" 2>&1
python3 "$T/bench_phase10.py" --mode raw \
  --config p10_A_bf16:A:bf16:$BIN --pairs 1 --gen 256 1024 \
  --out-dir "$OUT/final_raw_a_bf16" --chunk 192 --stage 20 \
  > "$OUT/final_raw_a_bf16.log" 2>&1
python3 "$T/bench_phase10.py" --mode raw --config p10_C_q8:C:q8_0:$BIN \
  --pairs 1 --gen 64 256 1024 --out-dir "$OUT/final_raw_c_q8" \
  --chunk 192 --stage 20 > "$OUT/final_raw_c_q8.log" 2>&1
python3 "$T/bench_phase10.py" --mode raw --config p10_A_q8:A:q8_0:$BIN \
  --pairs 1 --gen 256 --out-dir "$OUT/final_raw_a_q8" \
  --chunk 192 --stage 20 > "$OUT/final_raw_a_q8.log" 2>&1

# 4) 24K low-reasoning controlled transitions/decode (frozen refs may be swapped)
python3 "$T/bench_phase10.py" --mode hamburg \
  --config p10_C_bf16:C:bf16:$BIN --pairs 1 --gen 256 \
  --out-dir "$OUT/final_transition" --chunk 8192 --spill 46 --stage 16 \
  --reasoning low --temp 0

# 5) Client-observed HTTP/SSE TTFT (isolated localhost server; stops after run)
python3 "$T/bench_client_ttft.py" --tag c_bf16_none --profile C --kv bf16 \
  --prompt-file "$PROMPT" --reasoning none --max-tokens 64 --chunk 8192 \
  --spill 46 --stage 16 --requests 2
python3 "$T/bench_client_ttft.py" --tag c_bf16_low --profile C --kv bf16 \
  --prompt-file "$PROMPT" --reasoning low --max-tokens 96 --chunk 8192 \
  --spill 46 --stage 16 --requests 1
python3 "$T/bench_client_ttft.py" --tag c_q8_none --profile C --kv q8_0 \
  --prompt-file "$PROMPT" --reasoning none --max-tokens 64 --chunk 8192 \
  --spill 46 --stage 16 --requests 1
python3 "$T/bench_client_ttft.py" --tag a_bf16_none --profile A --kv bf16 \
  --prompt-file "$PROMPT" --reasoning none --max-tokens 64 --chunk 8192 \
  --spill 46 --stage 16 --requests 1

# 6) Persistent HTTP retrieval matrix (staged + broad + placements)
"$PY" "$T/retrieval_http10.py" --tag staged_c_bf16 --profile C --kv bf16 \
  --staged --gen 256 --chunk 8192 --spill 46 --stage 16 --reasoning high \
  --env STRATA_NC_TP_PHASE_RESIDENT=1
"$PY" "$T/retrieval_http10.py" --tag broad_c_bf16 --profile C --kv bf16 \
  --matrix broad --gen 256 --chunk 8192 --spill 46 --stage 16 --reasoning high
"$PY" "$T/retrieval_http10.py" --tag placements_c_bf16 --profile C --kv bf16 \
  --matrix placements --gen 256 --chunk 8192 --spill 46 --stage 16 --reasoning high

# 7) Krater-compatible local six-write probe (C flags via env)
python3 "$R/src-nemochonk/rdna3/nemochonk-tp/tools/krater_local_probe.py" write \
  --bin "$BIN" --out-dir "$OUT/krater_probe" --temp 1.0 --top-p 0.95 --seed 42 \
  --env STRATA_NC_ATTN_WMMA=1 --env STRATA_NC_W2_COL=1 --env STRATA_NC_ATTN_HILO=1
echo PHASE10_FINAL_DONE
