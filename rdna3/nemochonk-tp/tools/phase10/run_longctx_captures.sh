#!/usr/bin/env bash
# Phase 10 long-context teacher-forced captures + comparisons (8K/16K/24K/32K).
set -euo pipefail
R=/home/decode/AI/strata-rdna3
B=$R/build-nemochonk-phase-compact
T=$R/src-nemochonk/rdna3/nemochonk-tp/tools/phase10
PY=/home/decode/AI/.venv-strata/bin/python3
REF9=$B/results-opt/phase10/reference/ref-phase9-aab05988
NEW=$B/strata-nemochonk-pr
OUT=$B/results-opt/phase10/longctx_num2
COMMON=(--workdir "$OUT" --count-bin "$NEW" --chunk 4096 --ctx 32768
  --env STRATA_NC_TP_SPILL=40 --env STRATA_NC_TP_SPILL_STAGE=12
  --env STRATA_NC_SPILL_DECODE_RING=1 --env STRATA_NC_TP_PHASE_RESIDENT=1
  --env STRATA_NC_TP_PHASE_POLICY=krater --env STRATA_NC_TP_FAST_RELOAD=1
  --env STRATA_NC_GPU_PLAN=1 --env STRATA_NC_W2_COL_EXACT=0)
ENV_A=(--env STRATA_NC_ATTN_WMMA=0 --env STRATA_NC_W2_COL=0
  --env STRATA_NC_ATTN_HILO=1 --env STRATA_NC_PREFILL_KERNEL=bf16)
ENV_C=(--env STRATA_NC_ATTN_WMMA=1 --env STRATA_NC_W2_COL=1
  --env STRATA_NC_ATTN_HILO=1 --env STRATA_NC_PREFILL_KERNEL=bf16)
run_cap() {
  local tag=$1 bin=$2 kv=$3; shift 3
  if [ -f "$OUT/$tag.meta.json" ]; then
    echo "SKIP_EXISTING $tag"
  else
    "$PY" "$T/longctx_teacher10.py" "${COMMON[@]}" --capture-bin "$bin" --tag "$tag" --kv "$kv" "$@"
  fi
}
run_cap p9_A "$REF9" bf16 "${ENV_A[@]}"
run_cap p10_A "$NEW" bf16 "${ENV_A[@]}"
run_cap p9_C "$REF9" bf16 "${ENV_C[@]}"
run_cap p10_C "$NEW" bf16 "${ENV_C[@]}"
run_cap p10_C_q8 "$NEW" q8_0 "${ENV_C[@]}"
run_cmp() {
  local a=$1 b=$2 report=$3
  "$PY" "$T/longctx_teacher10.py" --workdir "$OUT" --ctx 32768 \
    --compare-a "$a" --compare-b "$b" --report "$OUT/$report" > "$OUT/$report.log" 2>&1
}
run_cmp p9_A p10_A compare_p9_A_vs_p10_A.json
run_cmp p9_C p10_C compare_p9_C_vs_p10_C.json
run_cmp p10_A p10_C compare_p10_A_vs_p10_C.json
run_cmp p10_C p10_C_q8 compare_p10_C_vs_p10_C_q8.json
echo LONGCTX_CAPTURES_DONE
