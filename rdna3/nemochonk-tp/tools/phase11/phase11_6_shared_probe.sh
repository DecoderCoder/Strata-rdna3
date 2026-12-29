#!/usr/bin/env bash
# Phase 11.6 shared stock-v9 teacher-forced logits + MTP probe on both targets.
set -euo pipefail
R=/home/decode/AI/strata-rdna3
B=$R/build-nemochonk-phase-compact
EP=$R/src-nemochonk/rdna3/nemochonk-tp/tools/nemochonk.eprof.mixed
STOCK=/home/decode/AI/models/Krater-Mistral-5-Nano-Basalt/Mistral-5-Nano-Preview-MXFP4.basalt
SIDE=$STOCK.mtp
UNC=/home/decode/AI/models/NemoChonk-Nano-95B-A7B-Preview-Uncensored-GGUF/MXFP4_MOE
OUT=$B/results-opt/phase11_6/shared_v9
mkdir -p "$OUT"
printf '%s\n' 'The capital of France is Paris. It is the largest city in France and is known for its rich history.' > "$OUT/teacher.txt"
export LD_LIBRARY_PATH=/opt/rocm/core-10.2/lib:/opt/rocm/lib
export HIP_VISIBLE_DEVICES=0,1
export STRATA_NC_TP_SPILL=46 STRATA_NC_TP_SPILL_STAGE=16 STRATA_NC_SPILL_DECODE_RING=1
cd "$B"
IDS=1,2599,9056,1398,10188,1460,13125,1046,3339,1460,1327,24996,11205,1320,10188,1413,1460,10540,1476,3644,11256,11463,1044,11844,1044,1413,182055,4078
for tgt in stock unc; do
  if [ "$tgt" = stock ]; then M=$STOCK; else M=$UNC; fi
  STRATA_NC_ENABLE_LOGIT_CAPTURE=1 STRATA_NC_LOGIT_CAPTURE_PATH="$OUT/logits_${tgt}.bin" \
    ./strata-nemochonk-pr --model "$M" --gpus 2 --tp 2 --ctx 8192 --chunk 192 --kv bf16 --profile C \
      --expert-profile "$EP" --reasoning none --temp 0 --seed 42 --cuda-graph 0 --cpu-threads 32 \
      --mtp 0 --teacher-force-file "$OUT/teacher.txt" > "$OUT/teacher_${tgt}.out" 2> "$OUT/teacher_${tgt}.err"
  STRATA_NC_EAGLE3=1 STRATA_NC_VERIFY_DIRECT=1 \
    ./strata-nemochonk-pr --model "$M" --gpus 2 --tp 2 --ctx 8192 --chunk 192 --kv bf16 --profile C \
      --expert-profile "$EP" --reasoning none --temp 0 --seed 42 --cuda-graph 0 --cpu-threads 32 \
      --mtp 1 --mtp-gguf "$SIDE" --mtp-depth 3 --mtp-adaptive 0 --mtp-sample 1 \
      --mtp-probe-out "$OUT/probe_${tgt}.csv" --mtp-probe-depth 3 --ids "$IDS" \
      > "$OUT/probe_${tgt}.out" 2> "$OUT/probe_${tgt}.err"
done
ls -l "$OUT"/*.csv "$OUT"/*.bin
head -n 3 "$OUT/probe_stock.csv"
