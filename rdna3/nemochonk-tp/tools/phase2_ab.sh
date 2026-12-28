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
REF=./strata-nemochonk-pr.ref-3f04-numval
CAND=./strata-nemochonk-pr
CHAT_PROMPT=$(python3 -c 'print("Explain in detail how a C++20 thread pool works. Include implementation examples, synchronization and shutdown handling."); [print(f"Record {i}: component {i*17} has value {i*31} and status active.") for i in range(64)]')
run_raw() { # bin tag gen
  local bin=$1 tag=$2 gen=$3
  timeout -k 10 220 "$bin" --model "$MODEL" --ids 1,21424 --gen "$gen" \
    --gpus 2 --tp 2 --ctx 8192 --chunk 128 --mtp 0 --cuda-graph 0 --cpu-threads 32 \
    --reasoning low --temp 0 --kv bf16 >"$OUT/${tag}.out" 2>"$OUT/${tag}.err"
  echo -n "$tag rc=$? "
  grep -E '\[nc\] pp:' "$OUT/${tag}.err" | tail -1
}
run_chat() { # bin tag
  local bin=$1 tag=$2
  timeout -k 10 220 "$bin" --model "$MODEL" --chat "$CHAT_PROMPT" --gen 256 \
    --gpus 2 --tp 2 --ctx 8192 --chunk 128 --mtp 0 --cuda-graph 0 --cpu-threads 32 \
    --reasoning low --temp 0 --kv bf16 >"$OUT/${tag}.out" 2>"$OUT/${tag}.err"
  echo -n "$tag rc=$? "
  grep -E '\[nc\] pp:' "$OUT/${tag}.err" | tail -1
}
run_bench() {
  timeout -k 10 220 "$CAND" --model "$MODEL" --gen 1 \
    --gpus 2 --tp 2 --ctx 8192 --chunk 128 --mtp 0 --cuda-graph 0 --cpu-threads 32 \
    --reasoning low --temp 0 --kv bf16 --bench --pp 1024,4096 --tg 0 --repeats 1 \
    >"$OUT/bench_res_1024_4096.out" 2>"$OUT/bench_res_1024_4096.err"
  echo -n "bench_res rc=$? "
  grep -E '\[nc\] pp:|bench' "$OUT/bench_res_1024_4096.err" | tail -2 || true
  grep -E '^\| Resident' "$OUT/bench_res_1024_4096.out" || true
}
echo "=== raw256 3 alternating pairs ==="
for pair in 1 2 3; do
  if [ "$pair" = "2" ]; then
    run_raw "$CAND" "raw256_pair${pair}_cand" 256
    run_raw "$REF" "raw256_pair${pair}_ref" 256
  else
    run_raw "$REF" "raw256_pair${pair}_ref" 256
    run_raw "$CAND" "raw256_pair${pair}_cand" 256
  fi
done
echo "=== raw1024 single pair ==="
run_raw "$REF" "raw1024_ref" 1024
run_raw "$CAND" "raw1024_cand" 1024
echo "=== chat1032+256 single pair ==="
run_chat "$REF" "chat256_ref"
run_chat "$CAND" "chat256_cand"
echo "=== resident prefill chunk128 1K/4K ==="
run_bench
echo "=== done ==="
