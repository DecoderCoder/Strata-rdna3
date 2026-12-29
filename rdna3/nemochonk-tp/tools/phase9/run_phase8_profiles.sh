#!/usr/bin/env bash
# Sequential fresh Phase 8 profiles on the frozen reference binary.
set -euo pipefail
R=/home/decode/AI/strata-rdna3
B=$R/build-nemochonk-phase-compact
T=$R/src-nemochonk/rdna3/nemochonk-tp/tools/phase9
REF=$B/results-opt/phase9/reference/ref-phase8-38515dc2
OUT=$B/results-opt/phase9/profiles
mkdir -p "$OUT"
run() { python3 "$T/profile_phase9.py" --bin "$REF" --out-dir "$OUT" "$@"; }

run --tag phase8_resident_1k --workload resident --chunk 192 --spill 0 --stage 20 --pp 1024 --ctx 8192 --gen 0
run --tag phase8_resident_4k --workload resident --chunk 192 --spill 0 --stage 20 --pp 4096 --ctx 8192 --gen 0
run --tag phase8_raw_decode --workload raw --chunk 192 --spill 0 --stage 20 --gen 64 --ctx 8192
run --tag phase8_hamburg_c4096 --workload hamburg --chunk 4096 --spill 40 --stage 12 --gen 4 --ctx 32768
run --tag phase8_hamburg_c8192 --workload hamburg --chunk 8192 --spill 46 --stage 16 --gen 4 --ctx 32768
run --tag phase8_longctx_decode --workload hamburg --chunk 8192 --spill 46 --stage 16 --gen 16 --ctx 32768 --reasoning high
