#!/usr/bin/env bash
# Reproduce frozen-baseline oracle O1/O2 for T=2 (d1) and T=4 (d3) on English.
set -u
R=/home/decode/AI/strata-rdna3
B=$R/build-nemochonk-phase-compact
BIN=$B/results-opt/phase11_3/baseline/strata-nemochonk-pr.baseline-927e0b6a
MODEL=/home/decode/AI/models/NemoChonk-Nano-95B-A7B-Preview-Uncensored-GGUF/MXFP4_MOE
EPROF=$R/src-nemochonk/rdna3/nemochonk-tp/tools/nemochonk.eprof.mixed
H10=/home/decode/AI/models/NemoChonk-MTP-EAGLE3-v10.gguf
DIAG=$B/results-opt/phase11/diagnostic
ORACLE=$B/results-opt/phase11/oracle
OUT=$B/results-opt/phase11_3/baseline/oracle
mkdir -p "$OUT"
CHAT=$(cat "$DIAG/workloads/english.txt")
export LD_LIBRARY_PATH=/opt/rocm/core-10.2/lib:/opt/rocm/lib
export HIP_VISIBLE_DEVICES=0,1
export STRATA_NC_TP_SPILL=40
export STRATA_NC_TP_SPILL_STAGE=10
export STRATA_NC_SPILL_DECODE_RING=1
export STRATA_NC_T1_CONSISTENT=1
export STRATA_NC_EAGLE3=1
export STRATA_NC_MTP_ROUND_TIMING=1
run() {
  local tag="$1"; local mode="$2"; local pct="$3"; local depth="$4"; local seed="${5:-4242}"
  echo "=== $tag mode=$mode pct=$pct depth=$depth seed=$seed ==="
  timeout 240 env STRATA_NC_SPEC_ORACLE_FILE="$ORACLE/english_parity_320.ids" STRATA_NC_SPEC_ORACLE_MODE="$mode" STRATA_NC_SPEC_ORACLE_ACCEPT_PCT="$pct" STRATA_NC_SPEC_ORACLE_SEED="$seed" "$BIN" --model "$MODEL" --gpus 2 --tp 2 --ctx 8192 --chunk 192 --kv bf16 --profile C --reasoning none --temp 0 --seed 42 --cuda-graph 0 --cpu-threads 32 --expert-profile "$EPROF" --chat "$CHAT" --gen 128 --mtp 1 --mtp-gguf "$H10" --mtp-depth "$depth" --mtp-adaptive 0 >"$OUT/${tag}.out" 2>"$OUT/${tag}.err"
  local rc=$?
  echo rc=$rc
  grep -aE '^\[nc\] pp:|^\[nc\] MTP:|^\[nc\]\[mtp-round\]' "$OUT/${tag}.err" | tail -6
  sha256sum "$OUT/${tag}.out" | cut -c1-16
}
{
  run baseline_O1_d1_targetonly target_only 100 1
  run baseline_O1_d3_targetonly target_only 100 3
  run baseline_O2_d1_full       full        100 1
  run baseline_O2_d3_full       full        100 3
} 2>&1 | tee "$OUT/summary.txt"
