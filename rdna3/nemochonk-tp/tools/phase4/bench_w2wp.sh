#!/usr/bin/env bash
set -uo pipefail
R=/home/decode/AI/strata-rdna3
B=$R/build-nemochonk-phase-compact
OUT=$B/results-opt/phase4/w2_warp_private
mkdir -p "$OUT"
cd "$B"
export LD_LIBRARY_PATH=/opt/rocm/core-10.2/lib:/opt/rocm/lib:${LD_LIBRARY_PATH:-}
export HIP_VISIBLE_DEVICES=0,1 GPU_MAX_HW_QUEUES=8 STRATA_NO_ARENA_THP=1
export STRATA_NC_DENSE_Q8=1 STRATA_NC_DENSE_Q4=1 STRATA_NC_PROGRESS=0
export STRATA_NC_ENABLE_SPILL_STATS=0 STRATA_NC_Q4_WMMA_DECODE=0
export STRATA_NC_TP_SPILL=0 STRATA_NC_TP_SPILL_STAGE=20 STRATA_NC_TP_PHASE_RESIDENT=0
export STRATA_NC_Q4_W8=0 STRATA_NC_PREFILL_W2_PARTIALS=0
MODEL=/home/decode/AI/models/NemoChonk-Nano-95B-A7B-Preview-Uncensored-GGUF/MXFP4_MOE
BIN=./strata-nemochonk-pr
for spec in "wp:STRATA_NC_W2_WARP_PRIVATE=1 STRATA_NC_W2_SLICED=0" "slice:STRATA_NC_W2_WARP_PRIVATE=0 STRATA_NC_W2_SLICED=1" "wp_then_slice:same" "wp_again:STRATA_NC_W2_WARP_PRIVATE=1 STRATA_NC_W2_SLICED=0" "slice_again:STRATA_NC_W2_WARP_PRIVATE=0 STRATA_NC_W2_SLICED=1"; do
  tag=${spec%%:*}; extra=${spec#*:}
  [ "$extra" = same ] && continue
  echo "=== $tag ($extra) ==="
  env $extra timeout -k 10 120 "$BIN" --model "$MODEL" --gen 1 --gpus 2 --tp 2 --ctx 8192 --chunk 256 --mtp 0 --cuda-graph 0 --cpu-threads 32 --reasoning low --temp 0 --kv bf16 --bench --pp 1024,4096,8192 --tg 0 --repeats 1 > "$OUT/${tag}.out" 2> "$OUT/${tag}.err"
  echo rc=$?
  cat "$OUT/${tag}.out"
  grep -aE 'ERROR|WARN|fault|OOM|cudaError|hipError' "$OUT/${tag}.err" | tail -3
done
