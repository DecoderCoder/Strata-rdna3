#!/usr/bin/env bash
# Phase 10: re-run the 890-position teacher-forced suite for A and C against
# the frozen Phase 9 reference (no reference repeat, no generation modes).
set -euo pipefail
R=/home/decode/AI/strata-rdna3
B=$R/build-nemochonk-phase-compact
T=$R/src-nemochonk/rdna3/nemochonk-tp/tools
PY=/home/decode/AI/.venv-strata/bin/python3
REF=$B/results-opt/phase10/reference/ref-phase9-aab05988
BIN=$B/strata-nemochonk-pr
export LD_LIBRARY_PATH=/opt/rocm/core-10.2/lib:/opt/rocm/lib
COMMON=(--reference "$REF" --candidate "$BIN" --chunk 4096 --skip-generation
  --no-reference-repeat --env STRATA_NC_TP_SPILL=40 --env STRATA_NC_TP_SPILL_STAGE=12
  --env STRATA_NC_TP_PHASE_RESIDENT=1 --env STRATA_NC_TP_PHASE_POLICY=krater
  --env STRATA_NC_TP_FAST_RELOAD=1 --env STRATA_NC_SPILL_DECODE_RING=1
  --env STRATA_NC_GPU_PLAN=1)
rm -rf /tmp/phase10-num-A /tmp/phase10-num-C
"$PY" "$T/numerical_suite.py" "${COMMON[@]}" \
  --workdir /tmp/phase10-num-A --report "$B/results-opt/phase10/numerics_A.json" \
  > "$B/results-opt/phase10/numerics_A.log" 2>&1
echo NUM_A_RC=$?
"$PY" "$T/numerical_suite.py" "${COMMON[@]}" \
  --workdir /tmp/phase10-num-C --report "$B/results-opt/phase10/numerics_C.json" \
  --env STRATA_NC_ATTN_WMMA=1 --env STRATA_NC_W2_COL=1 \
  --env STRATA_NC_ATTN_HILO=1 --env STRATA_NC_PREFILL_KERNEL=bf16 \
  > "$B/results-opt/phase10/numerics_C.log" 2>&1
echo NUM_C_RC=$?
tail -8 "$B/results-opt/phase10/numerics_A.log"
tail -8 "$B/results-opt/phase10/numerics_C.log"
echo PHASE10_NUMERICS_DONE
