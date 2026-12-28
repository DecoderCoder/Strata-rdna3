#!/usr/bin/env bash
set -uo pipefail
cd /home/decode/AI/strata-rdna3/build-nemochonk-phase-compact
OUT=results-opt/phase2
mkdir -p "$OUT"
export LD_LIBRARY_PATH=/opt/rocm/core-10.2/lib:/opt/rocm/lib:${LD_LIBRARY_PATH:-}
export HIP_VISIBLE_DEVICES=0,1 GPU_MAX_HW_QUEUES=8 STRATA_NO_ARENA_THP=1
export STRATA_NC_DENSE_Q8=1 STRATA_NC_DENSE_Q4=1 STRATA_NC_PROGRESS=0
export STRATA_NC_ENABLE_SPILL_STATS=0 STRATA_NC_Q4_WMMA_DECODE=0
export STRATA_NC_TP_SPILL=0 STRATA_NC_TP_SPILL_STAGE=20 STRATA_NC_TP_PHASE_RESIDENT=0
MODEL=/home/decode/AI/models/NemoChonk-Nano-95B-A7B-Preview-Uncensored-GGUF/MXFP4_MOE
for i in 1 2 3 4 5; do
  timeout -k 10 220 ./strata-nemochonk-pr --model "$MODEL" --ids 1,21424 --gen 64 \
    --gpus 2 --tp 2 --ctx 8192 --chunk 128 --mtp 0 --cuda-graph 0 --cpu-threads 32 \
    --reasoning low --temp 0 --kv bf16 >"$OUT/clean_load_${i}.out" 2>"$OUT/clean_load_${i}.err"
  rc=$?
  echo -n "load${i} rc=${rc} "
  grep -E '\[nc\] Loaded TP|\[nc\] pp:' "$OUT/clean_load_${i}.err" | tr '\n' ' '
  echo
done
