#!/usr/bin/env bash
# Re-run the unfinished O3 controlled-acceptance sweep (diagnostic only; never a
# production speed claim). Uses the Phase 11.3 fast-arithmetic oracle helper and
# current verify-direct binary; keeps artifacts under phase11_4/oracle_<profile>.
set -u
R=/home/decode/AI/strata-rdna3
B=$R/build-nemochonk-phase-compact
T=$R/src-nemochonk/rdna3/nemochonk-tp/tools
PROFILE=${PROFILE:-C}
OUT=${OUT_DIR:-$B/results-opt/phase11_4/oracle_${PROFILE}}
mkdir -p "$OUT"
export OUT_DIR="$OUT" PROFILE
bash "$T/phase11/phase11_3_oracle.sh" gen
bash "$T/phase11/phase11_3_oracle.sh" o3
