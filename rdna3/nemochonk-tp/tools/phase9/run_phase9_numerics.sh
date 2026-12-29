#!/usr/bin/env bash
# Phase 9 teacher-forced validation: exact default path and combined experimental fast path.
set -euo pipefail
R=/home/decode/AI/strata-rdna3
B=$R/build-nemochonk-phase-compact
T=$R/src-nemochonk/rdna3/nemochonk-tp/tools
REF=$B/results-opt/phase9/reference/ref-phase8-38515dc2
CAND=$B/strata-nemochonk-pr
PY=/home/decode/AI/.venv-strata/bin/python3
COMMON=(--reference "$REF" --candidate "$CAND" --chunk 4096 --skip-generation --no-reference-repeat
        --env STRATA_NC_TP_SPILL=40 --env STRATA_NC_TP_SPILL_STAGE=12
        --env STRATA_NC_TP_PHASE_RESIDENT=1 --env STRATA_NC_TP_PHASE_POLICY=krater
        --env STRATA_NC_TP_FAST_RELOAD=1 --env STRATA_NC_SPILL_DECODE_RING=1
        --env STRATA_NC_GPU_PLAN=1)
mkdir -p /tmp/phase9-num-exact /tmp/phase9-num-fast "$B/results-opt/phase9"
"$PY" "$T/numerical_suite.py" "${COMMON[@]}" \
  --workdir /tmp/phase9-num-exact \
  --report "$B/results-opt/phase9/numerics_exact.json" \
  > "$B/results-opt/phase9/numerics_exact.log" 2>&1
"$PY" "$T/numerical_suite.py" "${COMMON[@]}" \
  --workdir /tmp/phase9-num-fast \
  --report "$B/results-opt/phase9/numerics_fast_experimental.json" \
  --candidate-env STRATA_NC_ATTN_WMMA=1 \
  --candidate-env STRATA_NC_W2_COL=1 \
  --candidate-env STRATA_NC_ATTN_HILO=0 \
  --candidate-env STRATA_NC_PREFILL_KERNEL=fp16_tile128 \
  > "$B/results-opt/phase9/numerics_fast_experimental.log" 2>&1
echo NUMERICS_DONE
