#!/usr/bin/env bash
set -uo pipefail
R=/home/decode/AI/strata-rdna3
B=$R/build-nemochonk-phase-compact
OUT=$B/results-opt/phase4/gdp_toggle
mkdir -p "$OUT"
cd "$B"
export LD_LIBRARY_PATH=/opt/rocm/core-10.2/lib:/opt/rocm/lib:${LD_LIBRARY_PATH:-}
export HIP_VISIBLE_DEVICES=0,1 GPU_MAX_HW_QUEUES=8 STRATA_NO_ARENA_THP=1
export STRATA_NC_DENSE_Q8=1 STRATA_NC_DENSE_Q4=1 STRATA_NC_PROGRESS=0
export STRATA_NC_ENABLE_SPILL_STATS=0 STRATA_NC_Q4_WMMA_DECODE=0
export STRATA_NC_TP_SPILL=0 STRATA_NC_TP_SPILL_STAGE=20 STRATA_NC_TP_PHASE_RESIDENT=0
MODEL=/home/decode/AI/models/NemoChonk-Nano-95B-A7B-Preview-Uncensored-GGUF/MXFP4_MOE
BIN=results-opt/phase4/ref-2744be6a
for tag in wy128 scan2 wy0; do
  case $tag in wy128) extra="STRATA_NC_GDP_WY_MIN_T=128";; scan2) extra="STRATA_NC_GDP_SCAN=2";; wy0) extra="STRATA_NC_GDP_WY_MIN_T=0";; esac
  echo "=== $tag ($extra) ==="
  env $extra timeout -k 10 150 "$BIN" --model "$MODEL" --gen 1 --gpus 2 --tp 2 --ctx 8192 --chunk 256 --mtp 0 --cuda-graph 0 --cpu-threads 32 --reasoning low --temp 0 --kv bf16 --bench --pp 1024,4096,8192 --tg 0 --repeats 1 > "$OUT/${tag}.out" 2> "$OUT/${tag}.err"
  echo rc=$?
  cat "$OUT/${tag}.out"
  tail -2 "$OUT/${tag}.err"
done
