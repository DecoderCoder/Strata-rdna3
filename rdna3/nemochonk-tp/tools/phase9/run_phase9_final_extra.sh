#!/usr/bin/env bash
# Final Phase 9 profile, long-context, exact-W2/zero-stat and retrieval captures.
set -euo pipefail
R=/home/decode/AI/strata-rdna3
B=$R/build-nemochonk-phase-compact
T=$R/src-nemochonk/rdna3/nemochonk-tp/tools
BIN=$B/strata-nemochonk-pr
export LD_LIBRARY_PATH=/opt/rocm/core-10.2/lib:/opt/rocm/lib
OUT=$B/results-opt/phase9
mkdir -p "$OUT"

# 1. Fresh profile of the fastest experimental configuration on final binary.
python3 "$T/phase9/profile_phase9.py" --tag phase9_final_fast_c8192 --workload hamburg \
  --bin "$BIN" --chunk 8192 --spill 46 --stage 16 --gen 4 --ctx 32768 \
  --env STRATA_NC_ATTN_HILO=0 --env STRATA_NC_PREFILL_KERNEL=fp16_tile128
D=$OUT/profiles/phase9_final_fast_c8192
python3 "$T/analyze_prefill_profile.py" --kernel-csv "$D/trace_kernel_trace.csv" \
  --copy-csv "$D/trace_memory_copy_trace.csv" --json "$D/summary.json" > "$D/summary.txt"

# 2. Long-context final decode timing (gen96 low reasoning completes strict answer).
python3 "$T/phase8/run_single_bench.py" --bin "$BIN" \
  --out-dir "$OUT/longctx_decode_final" --tag longctx_final \
  --env STRATA_NC_ATTN_WMMA=1 --env STRATA_NC_W2_COL=1 \
  --env STRATA_NC_ATTN_HILO=0 --env STRATA_NC_PREFILL_KERNEL=fp16_tile128 \
  --gen 96 --chunk 8192 --spill 46 --stage 16 --ctx 32768 \
  --reasoning low --temp 0 --top-p 1.0

# 3. Exact BF16 column W2 end-to-end + zero activation statistics.
MODEL=/home/decode/AI/models/NemoChonk-Nano-95B-A7B-Preview-Uncensored-GGUF/MXFP4_MOE
touch "$OUT/hw_monitor.stop"
(
  while [ -f "$OUT/hw_monitor.stop" ]; do
    date -u +%T
    rocm-smi --showtemp --showuse --showpower --showmemuse 2>/dev/null | \
      grep -E 'GPU\[|Temperature|use|Power|Memory' || true
    sleep 1
  done
) > "$OUT/hw_monitor.log" 2>&1 &
MON_PID=$!
for mode in q8 exact; do
  mkdir -p "$OUT/raw_w2col_${mode}_zero"
  cd "$B"
  EXTRA=()
  if [ "$mode" = exact ]; then EXTRA=(STRATA_NC_W2_COL_EXACT=1); fi
  env HIP_VISIBLE_DEVICES=0,1 GPU_MAX_HW_QUEUES=8 STRATA_NO_ARENA_THP=1 \
      STRATA_NC_DENSE_Q8=1 STRATA_NC_DENSE_Q4=1 STRATA_NC_PROGRESS=0 \
      STRATA_NC_ENABLE_SPILL_STATS=0 STRATA_NC_Q4_WMMA_DECODE=0 \
      STRATA_NC_TP_SPILL=0 STRATA_NC_TP_SPILL_STAGE=20 STRATA_NC_TP_PHASE_RESIDENT=0 \
      STRATA_NC_GPU_PLAN=1 STRATA_NC_ATTN_WMMA=1 STRATA_NC_W2_COL=1 \
      STRATA_NC_MOE_ZERO_STATS=1 "${EXTRA[@]}" \
      /usr/bin/time -v timeout -k 10 180 "$BIN" --model "$MODEL" --ids 1,21424 --gen 256 \
      --gpus 2 --tp 2 --ctx 8192 --chunk 192 --mtp 0 --cuda-graph 0 --cpu-threads 32 \
      --reasoning low --temp 0 --top-p 1.0 --seed 42 --kv bf16 \
      > "$OUT/raw_w2col_${mode}_zero/run.out" 2> "$OUT/raw_w2col_${mode}_zero/run.err" || true
done
rm -f "$OUT/hw_monitor.stop"
wait "$MON_PID" || true
rocm-smi --showtemp --showuse --showpower --showmemuse > "$OUT/hw_final_state.log" 2>&1 || true

# 4. Final staged strict retrieval suite on fastest experimental config.
python3 "$T/phase7/retrieval_suite.py" --staged --bin "$BIN" \
  --out-dir "$OUT/retrieval_staged_fast" --gen 256 --ctx 32768 --chunk 8192 \
  --reasoning high --temp 0 --top-p 1.0 --seed 42 \
  --env STRATA_NC_ATTN_WMMA=1 --env STRATA_NC_W2_COL=1 \
  --env STRATA_NC_ATTN_HILO=0 --env STRATA_NC_PREFILL_KERNEL=fp16_tile128 \
  --env STRATA_NC_TP_SPILL=46 --env STRATA_NC_TP_SPILL_STAGE=16 \
  > "$OUT/retrieval_staged_fast.log" 2>&1 || true
echo EXTRA_DONE
