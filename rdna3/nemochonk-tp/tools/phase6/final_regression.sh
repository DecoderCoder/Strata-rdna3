#!/usr/bin/env bash
# Phase 6 regression performance checks: resident prefill, raw decode, chat, phase.
set -uo pipefail
R=/home/decode/AI/strata-rdna3
B=$R/build-nemochonk-phase-compact
OUT=$B/results-opt/phase6/regression
MODEL=/home/decode/AI/models/NemoChonk-Nano-95B-A7B-Preview-Uncensored-GGUF/MXFP4_MOE
REF=$B/results-opt/phase6/ref-phase5-4fdb3674
CAND=$B/strata-nemochonk-pr
mkdir -p "$OUT"
cd "$B"
unset STRATA_NC_GPU_PLAN STRATA_NC_ADAPTIVE_DISPATCH STRATA_NC_PREFILL_STAGE_CACHE \
      STRATA_NC_PLAN_PROFILE STRATA_NC_W2_SLICED STRATA_NC_Q4_MT STRATA_NC_Q4_W8 \
      STRATA_NC_W1_WARP_PRIVATE STRATA_NC_GDP_W8 STRATA_NC_GDP_SCAN STRATA_NC_GDP_WY_MIN_T \
      STRATA_NC_W2_WARP_PRIVATE STRATA_NC_PREFILL_W2_PARTIALS STRATA_NC_PREFILL_FP16 \
      STRATA_NC_MOE_TILE128 STRATA_NC_PREFILL_FP16_INTER STRATA_NC_PREFILL_KERNEL
export LD_LIBRARY_PATH=/opt/rocm/core-10.2/lib:/opt/rocm/lib:${LD_LIBRARY_PATH:-}
export HIP_VISIBLE_DEVICES=0,1 GPU_MAX_HW_QUEUES=8 STRATA_NO_ARENA_THP=1
export STRATA_NC_DENSE_Q8=1 STRATA_NC_DENSE_Q4=1 STRATA_NC_PROGRESS=0
export STRATA_NC_ENABLE_SPILL_STATS=0 STRATA_NC_Q4_WMMA_DECODE=0
echo "=== resident A/B (chunk256 spill0) ==="
export STRATA_NC_TP_SPILL=0 STRATA_NC_TP_SPILL_STAGE=20 STRATA_NC_TP_PHASE_RESIDENT=0
for which in ref cand; do
  if [ "$which" = ref ]; then BIN="$REF"; else BIN="$CAND"; fi
  timeout -k 10 150 "$BIN" --model "$MODEL" --gen 1 --gpus 2 --tp 2 --ctx 8192 --chunk 256 \
    --mtp 0 --cuda-graph 0 --cpu-threads 32 --reasoning low --temp 0 --kv bf16 \
    --bench --pp 1024,4096,8192 --tg 0 --repeats 1 > "$OUT/resident_$which.out" 2> "$OUT/resident_$which.err"
  echo "resident_$which rc=$?"
  grep -a '| Base |' "$OUT/resident_$which.out" | tail -3 || true
done
echo "=== decode raw256/raw1024/chat ==="
for gen in 256 1024; do
  timeout -k 10 150 "$CAND" --model "$MODEL" --ids 1,21424 --gen $gen \
    --gpus 2 --tp 2 --ctx 8192 --chunk 192 --mtp 0 --cuda-graph 0 --cpu-threads 32 \
    --reasoning low --temp 0 --kv bf16 > "$OUT/raw${gen}.out" 2> "$OUT/raw${gen}.err"
  echo "raw${gen} rc=$?"
  grep -aE '^\[nc\] pp:|^\[nc\] tg:|Loaded' "$OUT/raw${gen}.err" | tail -3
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
echo "chat256 rc=$?"
grep -aE '^\[nc\] pp:|^\[nc\] tg:|Loaded' "$OUT/chat256.err" | tail -3
echo "=== phase synthetic chunk16384 spill72 stage16 ==="
export STRATA_NC_TP_SPILL=72 STRATA_NC_TP_SPILL_STAGE=16 STRATA_NC_TP_PHASE_RESIDENT=1
export STRATA_NC_TP_PHASE_POLICY=krater STRATA_NC_TP_FAST_RELOAD=1
timeout -k 10 360 "$CAND" --model "$MODEL" --gen 1 --gpus 2 --tp 2 --ctx 32768 \
  --chunk 16384 --mtp 0 --cuda-graph 0 --cpu-threads 32 --reasoning low --temp 0 --kv bf16 \
  --expert-profile "$R/src-nemochonk/rdna3/nemochonk-tp/tools/nemochonk.eprof.mixed" \
  --bench --pp 16384,28650,32700 --tg 0 --repeats 1 > "$OUT/phase_1664.out" 2> "$OUT/phase_1664.err"
echo "phase1664 rc=$?"
grep -a '| Base |' "$OUT/phase_1664.out" | tail -4 || true
/opt/rocm/bin/rocm-smi --showtemp --showmeminfo vram 2>/dev/null | grep -E 'Temperature|VRAM Total' || true
journalctl -k -b --no-pager | grep -Ei 'device lost from bus|GPU Recovery Failed|ring .*timeout|PCIe Bus Error' | tail -5 || true
