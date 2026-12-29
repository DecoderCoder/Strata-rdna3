#!/usr/bin/env bash
# Near-32K capacity prompt (derived from Hamburg, no new download) with room for
# generation at ctx32768, plus optional 64K BF16 capacity probe.
set -u
R=/home/decode/AI/strata-rdna3
B=$R/build-nemochonk-phase-compact
T=$R/src-nemochonk/rdna3/nemochonk-tp/tools
OUT=${OUT_DIR:-$B/results-opt/phase11_4/near32k}
mkdir -p "$OUT" "$B/results-opt/phase11_4/workloads"
P=$B/results-opt/phase11_4/workloads/hamburg_near32k_prompt.txt
python3 "$T/phase11/phase11_4_make_near32k.py" \
  "$T/fixtures/krater/prompts/hamburg_prompt.txt" "$P"
export OUT_DIR="$OUT"
export PROFILE=C KV=bf16 TEMP=0 TOP_P=1.0 REASONING=none SEED=42
export CTX=32768 CHUNK=8192 SPILL=64 STAGE=16 RING=1
export EXTRA_ENV='STRATA_NC_TP_PHASE_RESIDENT=1,STRATA_NC_TP_PHASE_POLICY=krater,STRATA_NC_TP_FAST_RELOAD=1,STRATA_NC_GPU_PLAN=1'
TRACE=1 LOOKUP=3 LOOKUP_MAX_T=5 bash "$T/phase11/phase11_4_run_one.sh" near32k_auto5s auto 5 "$P" 64
bash "$T/phase11/phase11_4_run_one.sh" near32k_off off 0 "$P" 64
if [ "${RUN_64K:-0}" = "1" ]; then
  export CTX=65536 CHUNK=4096 SPILL=40 STAGE=12 RING=1
  export EXTRA_ENV=''
  bash "$T/phase11/phase11_4_run_one.sh" cap64k_off off 0 "$P" 32
fi
