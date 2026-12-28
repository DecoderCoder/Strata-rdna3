#!/usr/bin/env bash
# Verify candidate resident/raw/chat load actual requested chunks after deferred plan scratch.
set -uo pipefail
R=/home/decode/AI/strata-rdna3
B=$R/build-nemochonk-phase-compact
OUT=$B/results-opt/phase6/regression_postfix
MODEL=/home/decode/AI/models/NemoChonk-Nano-95B-A7B-Preview-Uncensored-GGUF/MXFP4_MOE
CAND=$B/strata-nemochonk-pr
mkdir -p "$OUT"; cd "$B"
unset STRATA_NC_GPU_PLAN STRATA_NC_ADAPTIVE_DISPATCH STRATA_NC_PREFILL_STAGE_CACHE \
      STRATA_NC_PLAN_PROFILE STRATA_NC_PREFILL_KERNEL STRATA_NC_MOE_TILE128_MIN_COUNT
export LD_LIBRARY_PATH=/opt/rocm/core-10.2/lib:/opt/rocm/lib:${LD_LIBRARY_PATH:-}
export HIP_VISIBLE_DEVICES=0,1 GPU_MAX_HW_QUEUES=8 STRATA_NO_ARENA_THP=1
export STRATA_NC_DENSE_Q8=1 STRATA_NC_DENSE_Q4=1 STRATA_NC_PROGRESS=0
export STRATA_NC_ENABLE_SPILL_STATS=0 STRATA_NC_Q4_WMMA_DECODE=0
export STRATA_NC_TP_SPILL=0 STRATA_NC_TP_SPILL_STAGE=20 STRATA_NC_TP_PHASE_RESIDENT=0
echo "=== resident cand chunk256 ==="
timeout -k 10 180 "$CAND" --model "$MODEL" --gen 1 --gpus 2 --tp 2 --ctx 8192 --chunk 256 \
  --mtp 0 --cuda-graph 0 --cpu-threads 32 --reasoning low --temp 0 --kv bf16 \
  --bench --pp 1024,4096,8192 --tg 0 --repeats 1 > "$OUT/resident_cand.out" 2> "$OUT/resident_cand.err"
echo "resident_cand rc=$?"; grep -a '| Base |' "$OUT/resident_cand.out" | tail -3; grep -a 'Loaded' "$OUT/resident_cand.err" | tail -1
echo "=== raw256/1024/chat cand ==="
for gen in 256 1024; do
  timeout -k 10 150 "$CAND" --model "$MODEL" --ids 1,21424 --gen $gen \
    --gpus 2 --tp 2 --ctx 8192 --chunk 192 --mtp 0 --cuda-graph 0 --cpu-threads 32 \
    --reasoning low --temp 0 --kv bf16 > "$OUT/raw${gen}.out" 2> "$OUT/raw${gen}.err"
  echo "raw${gen} rc=$?"; grep -aE '^\[nc\] pp:|^\[nc\] tg:|Loaded' "$OUT/raw${gen}.err" | tail -3
done
CHAT_PROMPT=$(python3 - <<'PY'
print("Explain in detail how a C++20 thread pool works. Include implementation examples, synchronization and shutdown handling.")
for i in range(64):
    print(f"Record {i}: component {i*17} has value {i*31} and status active.")
PY
)
timeout -k 10 150 "$CAND" --model "$MODEL" --chat "$CHAT_PROMPT" --gen 256 \
  --gpus 2 --tp 2 --ctx 8192 --chunk 192 --mtp 0 --cuda-graph 0 --cpu-threads 32 \
  --reasoning low --temp 0 --kv bf16 > "$OUT/chat256.out" 2> "$OUT/chat256.err"
echo "chat256 rc=$?"; grep -aE '^\[nc\] pp:|^\[nc\] tg:|Loaded' "$OUT/chat256.err" | tail -3
/opt/rocm/bin/rocm-smi --showtemp --showmeminfo vram 2>/dev/null | grep -E 'Temperature|VRAM Total' || true
journalctl -k -b --no-pager | grep -Ei 'device lost from bus|GPU Recovery Failed|ring .*timeout|PCIe Bus Error' | tail -5 || true
