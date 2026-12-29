#!/usr/bin/env bash
# Phase 11.3 fast-arithmetic oracle controls (profile C by default).
# Generates a clean fast-T1 token trajectory (ids-out) and runs O1 target-only,
# O2 full and O3 controlled acceptance with the new verify-direct path.
set -u
R=/home/decode/AI/strata-rdna3
B=$R/build-nemochonk-phase-compact
BIN=$B/strata-nemochonk-pr
MODEL=/home/decode/AI/models/NemoChonk-Nano-95B-A7B-Preview-Uncensored-GGUF/MXFP4_MOE
EPROF=$R/src-nemochonk/rdna3/nemochonk-tp/tools/nemochonk.eprof.mixed
H10=/home/decode/AI/models/NemoChonk-MTP-EAGLE3-v10.gguf
DIAG=$B/results-opt/phase11/diagnostic
PROFILE=${PROFILE:-C}
OUT=${OUT_DIR:-$B/results-opt/phase11_3/oracle_${PROFILE}}
mkdir -p "$OUT"
CHAT=$(cat "$DIAG/workloads/english.txt")
export LD_LIBRARY_PATH=/opt/rocm/core-10.2/lib:/opt/rocm/lib
export HIP_VISIBLE_DEVICES=0,1
export STRATA_NC_TP_SPILL=40
export STRATA_NC_TP_SPILL_STAGE=10
export STRATA_NC_SPILL_DECODE_RING=1
base_cmd() {
  local gen="$1"; shift
  "$BIN" --model "$MODEL" --gpus 2 --tp 2 --ctx 8192 --chunk 192 --kv bf16 \
    --profile "$PROFILE" --reasoning none --temp 0 --seed 42 --cuda-graph 0 --cpu-threads 32 \
    --expert-profile "$EPROF" --chat "$CHAT" --gen "$gen" "$@"
}
gen_oracle() {
  local tag="off_${PROFILE}_320"
  echo "=== generate $tag ==="
  (
    unset STRATA_NC_T1_CONSISTENT STRATA_NC_VERIFY_DIRECT STRATA_NC_EAGLE3
    unset STRATA_NC_MTP_ROUND_TIMING STRATA_NC_SPEC_ORACLE_FILE
    unset STRATA_NC_SPEC_ORACLE_MODE STRATA_NC_SPEC_ORACLE_ACCEPT_PCT STRATA_NC_SPEC_ORACLE_SEED
    base_cmd 320 --mtp 0 --ids-out "$OUT/english_fast_${PROFILE}_320.ids"
  ) >"$OUT/${tag}.out" 2>"$OUT/${tag}.err"
  echo rc=$?
  grep -aE '^\[nc\] pp:|^\[nc\] MTP:' "$OUT/${tag}.err" | tail -2
  wc -c "$OUT/english_fast_${PROFILE}_320.ids"
  echo "=== off ${PROFILE} gen128 ==="
  (
    unset STRATA_NC_T1_CONSISTENT STRATA_NC_VERIFY_DIRECT STRATA_NC_EAGLE3
    unset STRATA_NC_MTP_ROUND_TIMING STRATA_NC_SPEC_ORACLE_FILE
    unset STRATA_NC_SPEC_ORACLE_MODE STRATA_NC_SPEC_ORACLE_ACCEPT_PCT STRATA_NC_SPEC_ORACLE_SEED
    base_cmd 128 --mtp 0
  ) >"$OUT/off_${PROFILE}_128.out" 2>"$OUT/off_${PROFILE}_128.err"
  echo rc=$?
  grep -aE '^\[nc\] pp:' "$OUT/off_${PROFILE}_128.err" | tail -1
  sha256sum "$OUT/off_${PROFILE}_128.out"
}
oracle_run() {
  local tag="$1" mode="$2" pct="$3" depth="$4" gen="$5"
  echo "=== $tag mode=$mode pct=$pct depth=$depth ==="
  STRATA_NC_EAGLE3=1 STRATA_NC_VERIFY_DIRECT=1 STRATA_NC_MTP_ROUND_TIMING=1 \
  STRATA_NC_SPEC_ORACLE_FILE="$OUT/english_fast_${PROFILE}_320.ids" \
  STRATA_NC_SPEC_ORACLE_MODE="$mode" STRATA_NC_SPEC_ORACLE_ACCEPT_PCT="$pct" \
  STRATA_NC_SPEC_ORACLE_SEED=4242 \
    base_cmd "$gen" --mtp 1 --mtp-gguf "$H10" --mtp-depth "$depth" --mtp-adaptive 0 \
    >"$OUT/${tag}.out" 2>"$OUT/${tag}.err"
  local rc=$?
  echo rc=$rc
  grep -aE '^\[nc\] pp:|^\[nc\] MTP:|^\[nc-tp\]\[mtp-time\]' "$OUT/${tag}.err" | tail -4
  sha256sum "$OUT/${tag}.out"
}
case "${1:-all}" in
  gen) gen_oracle ;;
  o1o2)
    for d in 1 2 3 4 5; do
      oracle_run "O1_d${d}_targetonly" target_only 100 "$d" 128
      oracle_run "O2_d${d}_full" full 100 "$d" 128
    done
    ;;
  o3)
    for q in 0 45 69 86 95 100; do
      oracle_run "O3_q${q}_d3" target_only "$q" 3 128
    done
    ;;
  *)
    gen_oracle
    for d in 1 2 3 4 5; do
      oracle_run "O1_d${d}_targetonly" target_only 100 "$d" 128
      oracle_run "O2_d${d}_full" full 100 "$d" 128
    done
    for q in 0 45 69 86 95 100; do
      oracle_run "O3_q${q}_d3" target_only "$q" 3 128
    done
    ;;
esac
