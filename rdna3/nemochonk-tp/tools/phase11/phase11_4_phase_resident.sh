#!/usr/bin/env bash
# Actual phase-resident MTP/EAGLE-3 run on the real 24,287-token Hamburg fixture:
# ctx32768, chunk8192, BF16 KV, spill64/stage16/ring1, Krater phase policy,
# fast reload + GPU plan. High reasoning gen256 ends with strict final 34236.
set -u
R=/home/decode/AI/strata-rdna3
B=$R/build-nemochonk-phase-compact
T=$R/src-nemochonk/rdna3/nemochonk-tp/tools
P=$T/fixtures/krater/prompts/hamburg_prompt.txt
OUT=${OUT_DIR:-$B/results-opt/phase11_4/phase_resident}
mkdir -p "$OUT"
export OUT_DIR="$OUT"
export PROFILE=C CTX=32768 CHUNK=8192 KV=bf16 TEMP=0 TOP_P=1.0 REASONING=high SEED=42
export SPILL=64 STAGE=16 RING=1
export EXTRA_ENV='STRATA_NC_TP_PHASE_RESIDENT=1,STRATA_NC_TP_PHASE_POLICY=krater,STRATA_NC_TP_FAST_RELOAD=1,STRATA_NC_GPU_PLAN=1'
bash "$T/phase11/phase11_4_run_one.sh" long32k_off off 0 "$P" 256
TRACE=1 LOOKUP=3 LOOKUP_MAX_T=5 bash "$T/phase11/phase11_4_run_one.sh" long32k_auto5s auto 5 "$P" 256
