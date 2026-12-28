#!/usr/bin/env bash
set -uo pipefail
R=/home/decode/AI/strata-rdna3
B=$R/build-nemochonk-phase-compact
OUT=$B/results-opt/phase4/final_phase_ref
mkdir -p "$OUT"
cd "$B"
unset STRATA_NC_W2_SLICED STRATA_NC_Q4_MT STRATA_NC_Q4_W8 STRATA_NC_W1_WARP_PRIVATE STRATA_NC_GDP_W8 STRATA_NC_GDP_SCAN STRATA_NC_GDP_WY_MIN_T STRATA_NC_W2_WARP_PRIVATE STRATA_NC_PREFILL_W2_PARTIALS
export LD_LIBRARY_PATH=/opt/rocm/core-10.2/lib:/opt/rocm/lib:${LD_LIBRARY_PATH:-}
export HIP_VISIBLE_DEVICES=0,1 GPU_MAX_HW_QUEUES=8 STRATA_NO_ARENA_THP=1
export STRATA_NC_DENSE_Q8=1 STRATA_NC_DENSE_Q4=1 STRATA_NC_PROGRESS=0
export STRATA_NC_ENABLE_SPILL_STATS=0 STRATA_NC_Q4_WMMA_DECODE=0
export STRATA_NC_TP_SPILL=72 STRATA_NC_TP_SPILL_STAGE=16 STRATA_NC_TP_PHASE_RESIDENT=1
export STRATA_NC_TP_PHASE_POLICY=krater STRATA_NC_TP_FAST_RELOAD=1
MODEL=/home/decode/AI/models/NemoChonk-Nano-95B-A7B-Preview-Uncensored-GGUF/MXFP4_MOE
BIN=results-opt/phase4/ref-2744be6a
sha256sum "$BIN" > "$OUT/meta.txt"
( while true; do date -Is; rocm-smi --showtemp --showpower --showmeminfo vram 2>/dev/null | grep -E 'GPU\[[01]\].*(Temperature \(Sensor junction\)|Power|VRAM Total Used)' ; sleep 2; done ) > "$OUT/telemetry.log" 2>&1 &
MON=$!
trap 'kill $MON 2>/dev/null || true; wait $MON 2>/dev/null || true' EXIT
echo "=== phase chunk16384 spill72 stage16 bench 16K/28650/32700 repeats2 ==="
timeout -k 10 360 "$BIN" --model "$MODEL" --gen 1 --gpus 2 --tp 2 --ctx 32768 --chunk 16384 --mtp 0 --cuda-graph 0 --cpu-threads 32 --reasoning low --temp 0 --kv bf16 --expert-profile "$R/src-nemochonk/rdna3/nemochonk-tp/tools/nemochonk.eprof.mixed" --bench --pp 16384,28650,32700 --tg 0 --repeats 1 > "$OUT/bench_phase.out" 2> "$OUT/bench_phase.err"
echo rc=$?
grep -a '| Base |' "$OUT/bench_phase.out"
grep -aE 'Loaded|phase.*prefill|ERROR|WARN|fault|OOM|cudaMalloc|fallback' "$OUT/bench_phase.err" | tail -8
kill $MON 2>/dev/null || true
wait $MON 2>/dev/null || true
trap - EXIT

