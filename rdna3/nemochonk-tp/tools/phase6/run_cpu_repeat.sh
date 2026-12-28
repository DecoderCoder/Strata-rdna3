#!/usr/bin/env bash
set -uo pipefail
R=/home/decode/AI/strata-rdna3
B=$R/build-nemochonk-phase-compact
T=$R/src-nemochonk/rdna3/nemochonk-tp/tools
rm -rf /tmp/phase6-reentry/cpurepeat
/home/decode/AI/.venv-strata/bin/python3 "$T/numerical_suite.py" \
  --reference "$B/strata-nemochonk-pr" --candidate "$B/strata-nemochonk-pr" \
  --workdir /tmp/phase6-reentry/cpurepeat \
  --report "$B/results-opt/phase6/phase_reentry/numerics_cpu_repeat.json" \
  --chunk 4096 --skip-generation --no-reference-repeat \
  --env STRATA_NC_TP_SPILL=40 --env STRATA_NC_TP_SPILL_STAGE=12 \
  --env STRATA_NC_TP_PHASE_RESIDENT=1 --env STRATA_NC_TP_PHASE_POLICY=krater \
  --env STRATA_NC_TP_FAST_RELOAD=1 --env STRATA_NC_SPILL_DECODE_RING=1 \
  --env STRATA_NC_GPU_PLAN=0
