#!/usr/bin/env bash
# Run one Phase 11.4 engine case with exact effective args/env recorded.
# Positional: TAG MODE DEPTH WORKLOAD GEN
# MODE: off | loaded0 | fixed | legacy | auto | lookup
# Optional env: PROFILE CTX CHUNK KV TEMP TOP_P MIN_P SEED REASONING GEN? LOOKUP LOOKUP_MAX_T
#               MTP_SAMPLE FORCE TRACE ROUND_TIMING VERIFY_DIRECT PARITY EXTRA_ENV
# WORKLOAD: workload name under phase11 diagnostic workloads, "multi", or an
# absolute/relative prompt file path. For raw prompts set PROMPT_KIND=raw.
set -u
R=/home/decode/AI/strata-rdna3
B=$R/build-nemochonk-phase-compact
BIN=${BIN_OVERRIDE:-$B/strata-nemochonk-pr}
MODEL=$R/shared-models/NemoChonk-Nano-95B-A7B-Preview-Uncensored-GGUF/MXFP4_MOE
EPROF=$R/src-nemochonk/rdna3/nemochonk-tp/tools/nemochonk.eprof.mixed
H10=$R/shared-models/NemoChonk-MTP-EAGLE3-v10.gguf
DIAG=$B/results-opt/phase11/diagnostic
OUT=${OUT_DIR:-$B/results-opt/phase11_4/runs}
mkdir -p "$OUT"
TAG=${1:?tag}; MODE=${2:?mode}; DEPTH=${3:-3}; WORKLOAD=${4:-english}; GEN=${5:-128}
CTX=${CTX:-8192}; CHUNK=${CHUNK:-192}; PROFILE=${PROFILE:-C}; KV=${KV:-bf16}
CLI_TEMP=${TEMP:-0}; CLI_TOP_P=${TOP_P:-1.0}; CLI_MIN_P=${MIN_P:-0.005}
CLI_REASONING=${REASONING:-none}; CLI_SEED=${SEED:-42}
LOOKUP=${LOOKUP:-0}; LOOKUP_MAX_T=${LOOKUP_MAX_T:-5}
MTP_SAMPLE=${MTP_SAMPLE:-1}; VERIFY_DIRECT=${VERIFY_DIRECT:-1}; PARITY=${PARITY:-0}
PROMPT_KIND=${PROMPT_KIND:-chat}
unset TEMP TOP_P MIN_P REASONING
export LD_LIBRARY_PATH=/opt/rocm/core-10.2/lib:/opt/rocm/lib
export HIP_VISIBLE_DEVICES=0,1
export STRATA_NC_TP_SPILL=${SPILL:-40}
export STRATA_NC_TP_SPILL_STAGE=${STAGE:-10}
export STRATA_NC_SPILL_DECODE_RING=${RING:-1}
unset STRATA_NC_SPEC_ORACLE_FILE STRATA_NC_SPEC_ORACLE_MODE STRATA_NC_SPEC_ORACLE_ACCEPT_PCT STRATA_NC_SPEC_ORACLE_SEED
unset STRATA_NC_T1_CONSISTENT STRATA_NC_VERIFY_DIRECT STRATA_NC_MTP_ROUND_TIMING STRATA_NC_MTP_POLICY_TRACE STRATA_NC_MTP_POLICY_FORCE STRATA_NC_EAGLE3
if [ "$PARITY" = "1" ]; then export STRATA_NC_T1_CONSISTENT=1; fi
if [ "$VERIFY_DIRECT" = "1" ]; then export STRATA_NC_VERIFY_DIRECT=1; fi
if [ "${ROUND_TIMING:-0}" = "1" ]; then export STRATA_NC_MTP_ROUND_TIMING=1; fi
if [ "${TRACE:-0}" = "1" ]; then export STRATA_NC_MTP_POLICY_TRACE=1; fi
if [ -n "${FORCE:-}" ]; then export STRATA_NC_MTP_POLICY_FORCE="$FORCE"; fi
if [ -n "${EXTRA_ENV:-}" ]; then
  IFS=',' read -ra ENVPAIRS <<< "$EXTRA_ENV"
  for kv in "${ENVPAIRS[@]}"; do
    k=${kv%%=*}; v=${kv#*=}
    if [ "$k" = "$kv" ]; then continue; fi
    if [ "$v" = "__UNSET__" ]; then unset "$k"; else export "$k=$v"; fi
  done
fi
CMD=("$BIN" --model "$MODEL" --gpus 2 --tp 2 --ctx "$CTX" --chunk "$CHUNK" --kv "$KV" --profile "$PROFILE" --reasoning "$CLI_REASONING" --temp "$CLI_TEMP" --top-p "$CLI_TOP_P" --min-p "$CLI_MIN_P" --top-k 0 --seed "$CLI_SEED" --cuda-graph 0 --cpu-threads 32 --expert-profile "$EPROF" --gen "$GEN")
if [ "$WORKLOAD" = "multi" ]; then
  CMD+=(--chat-turns-file "$DIAG/workloads/multi.tsv")
elif [ -f "$WORKLOAD" ]; then
  PROMPT=$(cat "$WORKLOAD")
  if [ "$PROMPT_KIND" = "raw" ]; then CMD+=(--prompt "$PROMPT"); else CMD+=(--chat "$PROMPT"); fi
else
  PROMPT=$(cat "$DIAG/workloads/$WORKLOAD.txt")
  if [ "$PROMPT_KIND" = "raw" ]; then CMD+=(--prompt "$PROMPT"); else CMD+=(--chat "$PROMPT"); fi
fi
if [ "$MODE" = "off" ]; then
  CMD+=(--mtp 0)
  if [ "$LOOKUP" != "0" ]; then CMD+=(--lookup "$LOOKUP" --lookup-max-t "$LOOKUP_MAX_T"); fi
else
  export STRATA_NC_EAGLE3=1
  if [ "$MODE" = "loaded0" ]; then
    CMD+=(--mtp 1 --mtp-gguf "$H10" --mtp-depth 0 --mtp-adaptive 0)
  elif [ "$MODE" = "fixed" ]; then
    CMD+=(--mtp 1 --mtp-gguf "$H10" --mtp-depth "$DEPTH" --mtp-adaptive 0 --mtp-sample "$MTP_SAMPLE")
  elif [ "$MODE" = "legacy" ]; then
    CMD+=(--mtp 1 --mtp-gguf "$H10" --mtp-depth "$DEPTH" --mtp-adaptive 1 --mtp-sample "$MTP_SAMPLE")
  elif [ "$MODE" = "auto" ]; then
    CMD+=(--mtp 1 --mtp-gguf "$H10" --mtp-depth "$DEPTH" --mtp-adaptive 0 --mtp-policy auto --mtp-sample "$MTP_SAMPLE")
    if [ "$LOOKUP" != "0" ]; then CMD+=(--lookup "$LOOKUP" --lookup-max-t "$LOOKUP_MAX_T"); fi
  elif [ "$MODE" = "lookup" ]; then
    CMD+=(--mtp 0 --lookup "$LOOKUP" --lookup-max-t "$LOOKUP_MAX_T")
  else
    echo "bad mode $MODE" >&2; exit 2
  fi
fi
printf '%s\n' "${CMD[@]}" > "$OUT/${TAG}.cmd"
env | grep -E '^(STRATA_NC_|HIP_VISIBLE_DEVICES|LD_LIBRARY_PATH)' | sort > "$OUT/${TAG}.env"
# Do not wrap with /usr/bin/time -v: its "Command being timed" line would copy
# user prompt bytes into stderr logs. Engine placement/timing logs stay clean.
timeout ${TIMEOUT:-300} "${CMD[@]}" >"$OUT/${TAG}.out" 2>"$OUT/${TAG}.err"
RC=$?
echo "=== $TAG rc=$RC ==="
grep -aE '^\[nc\] pp:|^\[nc\] MTP:|^\[nc-tp\]\[verify\]|^\[nc-tp\]\[phase\]|mtp-policy|fallback|ERROR' "$OUT/${TAG}.err" | tail -20
sha256sum "$OUT/${TAG}.out" | cut -c1-64
exit $RC
