#!/usr/bin/env bash
# 890-position teacher-forced regression with active Phase 6 GPU plan on long chunk.
set -uo pipefail
R=/home/decode/AI/strata-rdna3
B=$R/build-nemochonk-phase-compact
T=$R/src-nemochonk/rdna3/nemochonk-tp/tools
W=/tmp/phase6-numval
mkdir -p "$W" "$B/results-opt/phase6"
/home/decode/AI/.venv-strata/bin/python3 "$T/numerical_suite.py" \
  --reference "$B/results-opt/phase6/ref-phase5-4fdb3674" \
  --candidate "$B/strata-nemochonk-pr" \
  --workdir "$W" \
  --report "$B/results-opt/phase6/numerics_phase6.json" \
  --chunk 4096 --skip-generation --no-reference-repeat \
  --env STRATA_NC_TP_SPILL=40 \
  --env STRATA_NC_TP_SPILL_STAGE=12 \
  --env STRATA_NC_TP_PHASE_RESIDENT=0 \
  --env STRATA_NC_SPILL_DECODE_RING=1 \
  --candidate-env STRATA_NC_GPU_PLAN=1
rc=$?
echo "numerics rc=$rc"
[ -f "$B/results-opt/phase6/numerics_phase6.json" ] && cat "$B/results-opt/phase6/numerics_phase6.json" | tail -30
exit $rc
