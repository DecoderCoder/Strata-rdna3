#!/usr/bin/env bash
# Phase-mode synthetic 16K/28.65K/32.7K benchmark (spill72/stage16).
set -uo pipefail
R=/home/decode/AI/strata-rdna3
B=$R/build-nemochonk-phase-compact
OUT=$B/results-opt/phase5/final_phase
mkdir -p "$OUT"
cd "$B"
unset STRATA_NC_W2_SLICED STRATA_NC_Q4_MT STRATA_NC_Q4_W8 STRATA_NC_W1_WARP_PRIVATE STRATA_NC_GDP_W8 STRATA_NC_GDP_SCAN STRATA_NC_GDP_WY_MIN_T STRATA_NC_W2_WARP_PRIVATE STRATA_NC_PREFILL_W2_PARTIALS STRATA_NC_PREFILL_FP16 STRATA_NC_MOE_TILE128 STRATA_NC_PREFILL_FP16_INTER STRATA_NC_PREFILL_KERNEL
export LD_LIBRARY_PATH=/opt/rocm/core-10.2/lib:/opt/rocm/lib:${LD_LIBRARY_PATH:-}
export HIP_VISIBLE_DEVICES=0,1 GPU_MAX_HW_QUEUES=8 STRATA_NO_ARENA_THP=1
export STRATA_NC_DENSE_Q8=1 STRATA_NC_DENSE_Q4=1 STRATA_NC_PROGRESS=0
export STRATA_NC_ENABLE_SPILL_STATS=0 STRATA_NC_Q4_WMMA_DECODE=0
export STRATA_NC_TP_SPILL=72 STRATA_NC_TP_SPILL_STAGE=16 STRATA_NC_TP_PHASE_RESIDENT=1
export STRATA_NC_TP_PHASE_POLICY=krater STRATA_NC_TP_FAST_RELOAD=1
MODEL=/home/decode/AI/models/NemoChonk-Nano-95B-A7B-Preview-Uncensored-GGUF/MXFP4_MOE
sha256sum ./strata-nemochonk-pr > "$OUT/meta.txt"
echo "=== phase chunk16384 spill72 stage16 bench 16K/28650/32700 repeats2 ==="
timeout -k 10 360 ./strata-nemochonk-pr --model "$MODEL" --gen 1 --gpus 2 --tp 2 --ctx 32768 \
  --chunk 16384 --mtp 0 --cuda-graph 0 --cpu-threads 32 --reasoning low --temp 0 --kv bf16 \
  --expert-profile "$R/src-nemochonk/rdna3/nemochonk-tp/tools/nemochonk.eprof.mixed" \
  --bench --pp 16384,28650,32700 --tg 0 --repeats 2 > "$OUT/bench_phase.out" 2> "$OUT/bench_phase.err"
echo rc=$?
grep -a '| Base |' "$OUT/bench_phase.out"
grep -aE 'Loaded|ERROR|WARN|fault|OOM|cudaMalloc|fallback' "$OUT/bench_phase.err" | tail -8
