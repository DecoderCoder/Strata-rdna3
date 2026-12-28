#!/usr/bin/env bash
set -uo pipefail
R=/home/decode/AI/strata-rdna3
B=$R/build-nemochonk-phase-compact
D=$B/results-opt/phase4/prof-prefill-1k-c256-w2wp
mkdir -p "$D"
cd "$B"
export LD_LIBRARY_PATH=/opt/rocm/core-10.2/lib:/opt/rocm/lib:${LD_LIBRARY_PATH:-}
export HIP_VISIBLE_DEVICES=0,1 GPU_MAX_HW_QUEUES=8 STRATA_NO_ARENA_THP=1
export STRATA_NC_DENSE_Q8=1 STRATA_NC_DENSE_Q4=1 STRATA_NC_PROGRESS=0
export STRATA_NC_ENABLE_SPILL_STATS=0 STRATA_NC_Q4_WMMA_DECODE=0
export STRATA_NC_TP_SPILL=0 STRATA_NC_TP_SPILL_STAGE=20 STRATA_NC_TP_PHASE_RESIDENT=0
export STRATA_NC_W2_WARP_PRIVATE=1 STRATA_NC_W2_SLICED=0 STRATA_NC_PREFILL_W2_PARTIALS=1 STRATA_NC_Q4_MT=2
MODEL=/home/decode/AI/models/NemoChonk-Nano-95B-A7B-Preview-Uncensored-GGUF/MXFP4_MOE
BIN=./strata-nemochonk-pr
/usr/bin/time -v -o "$D/time.txt" timeout -k 10 260 /opt/rocm/bin/rocprofv3 --kernel-trace --memory-copy-trace --output-format csv --output-directory "$D" -o prefill1k -- \
  "$BIN" --model "$MODEL" --gen 1 --gpus 2 --tp 2 --ctx 8192 --chunk 256 --mtp 0 --cuda-graph 0 --cpu-threads 32 --reasoning low --temp 0 --kv bf16 --bench --pp 1024 --tg 0 --repeats 1 > "$D/run.out" 2> "$D/run.err"
echo rc=$?
tail -5 "$D/run.out"
