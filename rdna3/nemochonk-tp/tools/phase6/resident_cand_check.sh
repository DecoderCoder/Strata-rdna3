#!/usr/bin/env bash
set -uo pipefail
R=/home/decode/AI/strata-rdna3; B=$R/build-nemochonk-phase-compact; OUT=$B/results-opt/phase6/regression_postfix
MODEL=/home/decode/AI/models/NemoChonk-Nano-95B-A7B-Preview-Uncensored-GGUF/MXFP4_MOE
export LD_LIBRARY_PATH=/opt/rocm/core-10.2/lib:/opt/rocm/lib HIP_VISIBLE_DEVICES=0,1 GPU_MAX_HW_QUEUES=8 STRATA_NO_ARENA_THP=1
export STRATA_NC_DENSE_Q8=1 STRATA_NC_DENSE_Q4=1 STRATA_NC_PROGRESS=0 STRATA_NC_ENABLE_SPILL_STATS=0 STRATA_NC_Q4_WMMA_DECODE=0
export STRATA_NC_TP_SPILL=0 STRATA_NC_TP_SPILL_STAGE=20 STRATA_NC_TP_PHASE_RESIDENT=0
unset STRATA_NC_GPU_PLAN STRATA_NC_ADAPTIVE_DISPATCH STRATA_NC_PREFILL_STAGE_CACHE STRATA_NC_PREFILL_KERNEL
cd "$B"
timeout -k 10 180 ./strata-nemochonk-pr --model "$MODEL" --gen 1 --gpus 2 --tp 2 --ctx 8192 --chunk 256 \
  --mtp 0 --cuda-graph 0 --cpu-threads 32 --reasoning low --temp 0 --kv bf16 \
  --bench --pp 1024,4096,8192 --tg 0 --repeats 1 > "$OUT/resident_cand_final.out" 2> "$OUT/resident_cand_final.err"
rc=$?; echo "rc=$rc"; grep -a '| Base |' "$OUT/resident_cand_final.out" | tail -3; grep -a 'Loaded' "$OUT/resident_cand_final.err" | tail -1
