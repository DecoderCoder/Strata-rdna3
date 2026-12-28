#!/usr/bin/env bash
# Resident raw256/raw1024/chat1032+256 decode checks on the current candidate.
set -uo pipefail
R=/home/decode/AI/strata-rdna3
B=$R/build-nemochonk-phase-compact
OUT=$B/results-opt/phase5/final_decode
mkdir -p "$OUT"
cd "$B"
unset STRATA_NC_W2_SLICED STRATA_NC_Q4_MT STRATA_NC_Q4_W8 STRATA_NC_W1_WARP_PRIVATE STRATA_NC_GDP_W8 STRATA_NC_GDP_SCAN STRATA_NC_GDP_WY_MIN_T STRATA_NC_PREFILL_FP16 STRATA_NC_MOE_TILE128 STRATA_NC_PREFILL_FP16_INTER STRATA_NC_PREFILL_KERNEL
export LD_LIBRARY_PATH=/opt/rocm/core-10.2/lib:/opt/rocm/lib:${LD_LIBRARY_PATH:-}
export HIP_VISIBLE_DEVICES=0,1 GPU_MAX_HW_QUEUES=8 STRATA_NO_ARENA_THP=1
export STRATA_NC_DENSE_Q8=1 STRATA_NC_DENSE_Q4=1 STRATA_NC_PROGRESS=0
export STRATA_NC_ENABLE_SPILL_STATS=0 STRATA_NC_Q4_WMMA_DECODE=0
export STRATA_NC_TP_SPILL=0 STRATA_NC_TP_SPILL_STAGE=20 STRATA_NC_TP_PHASE_RESIDENT=0
MODEL=/home/decode/AI/models/NemoChonk-Nano-95B-A7B-Preview-Uncensored-GGUF/MXFP4_MOE
sha256sum ./strata-nemochonk-pr > "$OUT/meta.txt"
for gen in 256 1024; do
  echo "=== raw$gen candidate ==="
  timeout -k 10 150 ./strata-nemochonk-pr --model "$MODEL" --ids 1,21424 --gen $gen \
    --gpus 2 --tp 2 --ctx 8192 --chunk 192 --mtp 0 --cuda-graph 0 --cpu-threads 32 \
    --reasoning low --temp 0 --kv bf16 > "$OUT/raw${gen}.out" 2> "$OUT/raw${gen}.err"
  echo rc=$?
  grep -aE '^\[nc\] pp:|Loaded' "$OUT/raw${gen}.err" | tail -2
done
CHAT_PROMPT=$(python3 - <<'PY'
print("Explain in detail how a C++20 thread pool works. Include implementation examples, synchronization and shutdown handling.")
for i in range(64):
    print(f"Record {i}: component {i*17} has value {i*31} and status active.")
PY
)
echo "=== chat1032+256 candidate ==="
timeout -k 10 150 ./strata-nemochonk-pr --model "$MODEL" --chat "$CHAT_PROMPT" --gen 256 \
  --gpus 2 --tp 2 --ctx 8192 --chunk 192 --mtp 0 --cuda-graph 0 --cpu-threads 32 \
  --reasoning low --temp 0 --kv bf16 > "$OUT/chat256.out" 2> "$OUT/chat256.err"
echo rc=$?
grep -aE '^\[nc\] pp:|Loaded|VRAM expert hits' "$OUT/chat256.err" | tail -3
