#!/usr/bin/env bash
# Run one Phase 11.3 CLI case.
# Args: TAG VARIANT DEPTH WORKLOAD GEN PARITY(0|1) [KEY=VALUE extra env...]
# Env overrides: PROFILE CTX CHUNK KV REASONING BIN_OVERRIDE OUT_DIR
set -u
R=/home/decode/AI/strata-rdna3
B=$R/build-nemochonk-phase-compact
BIN=${BIN_OVERRIDE:-$B/strata-nemochonk-pr}
MODEL=/home/decode/AI/models/NemoChonk-Nano-95B-A7B-Preview-Uncensored-GGUF/MXFP4_MOE
EPROF=$R/src-nemochonk/rdna3/nemochonk-tp/tools/nemochonk.eprof.mixed
H10=/home/decode/AI/models/NemoChonk-MTP-EAGLE3-v10.gguf
DIAG=$B/results-opt/phase11/diagnostic
OUT=${OUT_DIR:-$B/results-opt/phase11_3/runs}
mkdir -p "$OUT"
TAG=${1:?tag}; VARIANT=${2:?off|d1|d2|d3|d4|d5|adapt}; DEPTH=${3:-0}; WORKLOAD=${4:-english}; GEN=${5:-128}; PARITY=${6:-0}
shift 6 || true
CTX=${CTX:-8192}
CHUNK=${CHUNK:-192}
PROFILE=${PROFILE:-C}
KV=${KV:-bf16}
# Do not leak generic TEMP/TOP_P/REASONING names into the engine/ROCm
# environment; keep CLI controls in task-specific variables.
CLI_TEMP=${TEMP:-0}
CLI_TOP_P=${TOP_P:-1.0}
CLI_REASONING=${REASONING:-none}
unset TEMP TOP_P REASONING
if [ "$VARIANT" = "off" ]; then
  DEPTH=0
fi
export LD_LIBRARY_PATH=/opt/rocm/core-10.2/lib:/opt/rocm/lib
export HIP_VISIBLE_DEVICES=0,1
export STRATA_NC_TP_SPILL=40
export STRATA_NC_TP_SPILL_STAGE=10
export STRATA_NC_SPILL_DECODE_RING=1
unset STRATA_NC_SPEC_ORACLE_FILE STRATA_NC_SPEC_ORACLE_MODE STRATA_NC_SPEC_ORACLE_ACCEPT_PCT STRATA_NC_SPEC_ORACLE_SEED STRATA_NC_T1_CONSISTENT STRATA_NC_VERIFY_DIRECT STRATA_NC_MTP_ROUND_TIMING
if [ "$PARITY" = "1" ]; then export STRATA_NC_T1_CONSISTENT=1; fi
for kv in "$@"; do
  k=${kv%%=*}; v=${kv#*=}
  if [ "$v" = "__UNSET__" ]; then unset "$k"; else export "$k=$v"; fi
done
CMD=("$BIN" --model "$MODEL" --gpus 2 --tp 2 --ctx "$CTX" --chunk "$CHUNK" --kv "$KV" --profile "$PROFILE" --reasoning "$CLI_REASONING" --temp "$CLI_TEMP" --top-p "$CLI_TOP_P" --seed 42 --cuda-graph 0 --cpu-threads 32 --expert-profile "$EPROF" --gen "$GEN")
if [ -n "${FIXED_IDS:-}" ]; then
  CMD+=(--ids "$FIXED_IDS")
elif [ "$WORKLOAD" = "multi" ]; then
  CMD+=(--chat-turns-file "$DIAG/workloads/multi.tsv")
elif [ -f "$WORKLOAD" ]; then
  PROMPT=$(cat "$WORKLOAD")
  CMD+=(--chat "$PROMPT")
else
  PROMPT=$(cat "$DIAG/workloads/$WORKLOAD.txt" 2>/dev/null || echo "Explain speculative decoding in one paragraph.")
  CMD+=(--chat "$PROMPT")
fi
if [ "$VARIANT" = "off" ]; then
  CMD+=(--mtp 0)
else
  export STRATA_NC_EAGLE3=1
  CMD+=(--mtp 1 --mtp-gguf "$H10" --mtp-depth "$DEPTH" --mtp-adaptive 0)
fi
printf '%s\n' "${CMD[@]}" > "$OUT/${TAG}.cmd"
env | grep -E '^(STRATA_NC_|HIP_VISIBLE_DEVICES|LD_LIBRARY_PATH)' | sort > "$OUT/${TAG}.env"
/usr/bin/time -v timeout 300 "${CMD[@]}" >"$OUT/${TAG}.out" 2>"$OUT/${TAG}.err"
RC=$?
echo "=== $TAG rc=$RC ==="
grep -aE '^\[nc\] pp:|^\[nc\] MTP:|^\[nc\]\[mtp-round\]|^\[nc\]\[plan\]|^\[nc-tp\]\[phase\]|^\[nc\]\[timing\]' "$OUT/${TAG}.err" | tail -12
sha256sum "$OUT/${TAG}.out" | cut -c1-64
grep -aE 'Maximum resident|Elapsed' "$OUT/${TAG}.err" | tail -2
