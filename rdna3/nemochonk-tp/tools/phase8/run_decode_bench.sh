#!/usr/bin/env bash
# Phase 8 raw decode comparison: Reference A/B binary vs current candidate.
set -euo pipefail
R=/home/decode/AI/strata-rdna3
B=$R/build-nemochonk-phase-compact
OUT=${1:-$B/results-opt/phase8/decode}
REF=${REF:-$B/results-opt/phase8/reference/ref-phase7-c259-8ea57eb9}
CAND=${CAND:-$B/strata-nemochonk-pr}
MODEL=/home/decode/AI/models/NemoChonk-Nano-95B-A7B-Preview-Uncensored-GGUF/MXFP4_MOE
mkdir -p "$OUT"
unset STRATA_NC_GPU_PLAN STRATA_NC_Q4_TILE STRATA_NC_W2_COL STRATA_NC_PREFILL_KERNEL \
      STRATA_NC_ATTN_WMMA STRATA_NC_PREFILL_FP16 STRATA_NC_MOE_TILE128 \
      STRATA_NC_PREFILL_FP16_INTER STRATA_NC_PREFILL_W2_PARTIALS
export LD_LIBRARY_PATH=/opt/rocm/core-10.2/lib:/opt/rocm/lib:${LD_LIBRARY_PATH:-}
export HIP_VISIBLE_DEVICES=0,1 GPU_MAX_HW_QUEUES=8 STRATA_NO_ARENA_THP=1
export STRATA_NC_DENSE_Q8=1 STRATA_NC_DENSE_Q4=1 STRATA_NC_PROGRESS=0
export STRATA_NC_ENABLE_SPILL_STATS=0 STRATA_NC_Q4_WMMA_DECODE=0
export STRATA_NC_TP_SPILL=0 STRATA_NC_TP_SPILL_STAGE=20 STRATA_NC_TP_PHASE_RESIDENT=0
cd "$B"
for which in refa refb cand cand_w2col; do
  case "$which" in
    refa) BIN="$REF"; export STRATA_NC_ATTN_WMMA=0; unset STRATA_NC_W2_COL;;
    refb) BIN="$REF"; export STRATA_NC_ATTN_WMMA=1; unset STRATA_NC_W2_COL;;
    cand) BIN="$CAND"; export STRATA_NC_ATTN_WMMA=1; unset STRATA_NC_W2_COL;;
    cand_w2col) BIN="$CAND"; export STRATA_NC_ATTN_WMMA=1; export STRATA_NC_W2_COL=1;;
  esac
  for gen in 256 1024; do
    timeout -k 10 180 "$BIN" --model "$MODEL" --ids 1,21424 --gen "$gen" \
      --gpus 2 --tp 2 --ctx 8192 --chunk 192 --mtp 0 --cuda-graph 0 --cpu-threads 32 \
      --reasoning low --temp 0 --kv bf16 \
      > "$OUT/${which}_raw${gen}.out" 2> "$OUT/${which}_raw${gen}.err"
    echo "$which raw$gen: $(grep -aE '^\[nc\] pp:|^\[nc\] tg:' "$OUT/${which}_raw${gen}.err" | tail -1)"
  done
done
