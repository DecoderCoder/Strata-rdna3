#!/usr/bin/env bash
# Diagnostic-only MTP trace (noisy tracing disabled in timing runs).
set -euo pipefail
R=/home/decode/AI/strata-rdna3
B=$R/build-nemochonk-phase-compact
EP=$R/src-nemochonk/rdna3/nemochonk-tp/tools/nemochonk.eprof.mixed
STOCK=/home/decode/AI/models/Krater-Mistral-5-Nano-Basalt/Mistral-5-Nano-Preview-MXFP4.basalt
SIDE=$STOCK.mtp
UNC=/home/decode/AI/models/NemoChonk-Nano-95B-A7B-Preview-Uncensored-GGUF/MXFP4_MOE
DIAG=$B/results-opt/phase11/diagnostic/workloads
OUT=$B/results-opt/phase11_6/shared_v9
export LD_LIBRARY_PATH=/opt/rocm/core-10.2/lib:/opt/rocm/lib
export HIP_VISIBLE_DEVICES=0,1
export STRATA_NC_TP_SPILL=46 STRATA_NC_TP_SPILL_STAGE=16 STRATA_NC_SPILL_DECODE_RING=1
export STRATA_NC_EAGLE3=1 STRATA_NC_VERIFY_DIRECT=1 STRATA_NC_MTP_TRACE=1
PROMPT=$(cat "$DIAG/english.txt")
cd "$B"
for tgt in stock unc; do
  if [ "$tgt" = stock ]; then M=$STOCK; else M=$UNC; fi
  ./strata-nemochonk-pr --model "$M" --gpus 2 --tp 2 --ctx 8192 --chunk 192 --kv bf16 --profile C \
    --expert-profile "$EP" --reasoning none --temp 0 --seed 42 --cuda-graph 0 --cpu-threads 32 \
    --mtp 1 --mtp-gguf "$SIDE" --mtp-depth 3 --mtp-adaptive 0 --mtp-sample 1 \
    --chat "$PROMPT" --gen 128 > "$OUT/trace_${tgt}.out" 2> "$OUT/trace_${tgt}.err"
done
wc -l "$OUT/trace_stock.err" "$OUT/trace_unc.err"
