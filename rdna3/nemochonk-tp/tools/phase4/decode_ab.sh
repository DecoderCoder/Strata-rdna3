#!/usr/bin/env bash
set -uo pipefail
R=/home/decode/AI/strata-rdna3
B=$R/build-nemochonk-phase-compact
OUT=$B/results-opt/phase4/final_ab_decode
mkdir -p "$OUT"
cd "$B"
unset STRATA_NC_W2_WARP_PRIVATE STRATA_NC_W2_SLICED STRATA_NC_PREFILL_W2_PARTIALS STRATA_NC_Q4_MT STRATA_NC_Q4_W8 STRATA_NC_W1_WARP_PRIVATE STRATA_NC_GDP_W8 STRATA_NC_GDP_SCAN STRATA_NC_GDP_WY_MIN_T
export LD_LIBRARY_PATH=/opt/rocm/core-10.2/lib:/opt/rocm/lib:${LD_LIBRARY_PATH:-}
export HIP_VISIBLE_DEVICES=0,1 GPU_MAX_HW_QUEUES=8 STRATA_NO_ARENA_THP=1
export STRATA_NC_DENSE_Q8=1 STRATA_NC_DENSE_Q4=1 STRATA_NC_PROGRESS=0
export STRATA_NC_ENABLE_SPILL_STATS=0 STRATA_NC_Q4_WMMA_DECODE=0
export STRATA_NC_TP_SPILL=0 STRATA_NC_TP_SPILL_STAGE=20 STRATA_NC_TP_PHASE_RESIDENT=0
MODEL=/home/decode/AI/models/NemoChonk-Nano-95B-A7B-Preview-Uncensored-GGUF/MXFP4_MOE
REF=results-opt/phase4/ref-2744be6a
CAND=./strata-nemochonk-pr
run_one() { local tag=$1 bin=$2; timeout -k 10 100 "$bin" --model "$MODEL" --ids 1,21424 --gen 256 --gpus 2 --tp 2 --ctx 8192 --chunk 192 --mtp 0 --cuda-graph 0 --cpu-threads 32 --reasoning low --temp 0 --kv bf16 > "$OUT/${tag}.out" 2> "$OUT/${tag}.err"; echo "$tag rc=$?"; grep -a '^\[nc\] pp:' "$OUT/${tag}.err"; }
for pair in 1 2 3; do
  if [ $((pair % 2)) -eq 1 ]; then order="A B"; else order="B A"; fi
  for which in $order; do
    if [ "$which" = A ]; then run_one "pair${pair}_A_ref" "$REF"; else run_one "pair${pair}_B_cand" "$CAND"; fi
  done
done
