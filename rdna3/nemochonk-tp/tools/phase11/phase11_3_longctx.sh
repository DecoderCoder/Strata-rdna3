#!/usr/bin/env bash
# 32K BF16 phase-resident spill64/stage16 on the real 24,277-token Hamburg prompt.
set -u
R=/home/decode/AI/strata-rdna3
B=$R/build-nemochonk-phase-compact
T=$R/src-nemochonk/rdna3/nemochonk-tp/tools
P=$T/fixtures/krater/prompts/hamburg_prompt.txt
OUT=${OUT_DIR:-$B/results-opt/phase11_3/longctx_phase}
mkdir -p "$OUT"
export PROFILE=C CTX=32768 CHUNK=8192 OUT_DIR="$OUT"
export TEMP=0 TOP_P=1.0 REASONING=none
bash "$T/phase11/phase11_3_run_one.sh" long32k_off off 0 "$P" 128 0 \
  STRATA_NC_TP_SPILL=64 STRATA_NC_TP_SPILL_STAGE=16 \
  STRATA_NC_TP_PHASE_RESIDENT=1 STRATA_NC_TP_PHASE_POLICY=krater \
  STRATA_NC_TP_FAST_RELOAD=1 STRATA_NC_GPU_PLAN=1
bash "$T/phase11/phase11_3_run_one.sh" long32k_d3 d3 3 "$P" 128 0 \
  STRATA_NC_TP_SPILL=64 STRATA_NC_TP_SPILL_STAGE=16 \
  STRATA_NC_TP_PHASE_RESIDENT=1 STRATA_NC_TP_PHASE_POLICY=krater \
  STRATA_NC_TP_FAST_RELOAD=1 STRATA_NC_GPU_PLAN=1 STRATA_NC_VERIFY_DIRECT=1
