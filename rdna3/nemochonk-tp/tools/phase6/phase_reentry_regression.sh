#!/usr/bin/env bash
# Regression: repeated long prefill -> decode -> long prefill -> decode with
# phase residency enabled, plus the 890-position teacher-forced suite.
# Verifies GDP WY alias rebinding/capacity after tp_phase_resize_scratch.
set -uo pipefail
R=/home/decode/AI/strata-rdna3
B=$R/build-nemochonk-phase-compact
T=$R/src-nemochonk/rdna3/nemochonk-tp/tools
BIN=${1:-$B/strata-nemochonk-pr}
OUT=$B/results-opt/phase6/phase_reentry
MODEL=/home/decode/AI/models/NemoChonk-Nano-95B-A7B-Preview-Uncensored-GGUF/MXFP4_MOE
mkdir -p "$OUT" /tmp/phase6-reentry
START=$(date --iso-8601=seconds)
export LD_LIBRARY_PATH=/opt/rocm/core-10.2/lib:/opt/rocm/lib:${LD_LIBRARY_PATH:-}
export HIP_VISIBLE_DEVICES=0,1 GPU_MAX_HW_QUEUES=8 STRATA_NO_ARENA_THP=1
export STRATA_NC_DENSE_Q8=1 STRATA_NC_DENSE_Q4=1 STRATA_NC_PROGRESS=0
export STRATA_NC_ENABLE_SPILL_STATS=0 STRATA_NC_Q4_WMMA_DECODE=0
unset STRATA_NC_GPU_PLAN STRATA_NC_ADAPTIVE_DISPATCH STRATA_NC_PREFILL_STAGE_CACHE
export STRATA_NC_TP_SPILL=40 STRATA_NC_TP_SPILL_STAGE=12 STRATA_NC_TP_PHASE_RESIDENT=1
export STRATA_NC_TP_PHASE_POLICY=krater STRATA_NC_TP_FAST_RELOAD=1 STRATA_NC_SPILL_DECODE_RING=1
export STRATA_NC_GDP_WY_MIN_T=4096 STRATA_NC_GDP_SCAN=0

# Build two >4160-token prompts; @prefix 4096 forces long prefill, trailing text
# gives 64 teacher-forced decode positions on each prompt in ONE process.
python3 - "$OUT/phase_reentry_prompts.txt" <<'PY'
import sys
sent1 = "The quick brown fox jumps over the lazy dog near the river bank. "
sent2 = "A careful engineer profiles kernels, checks numerical parity and records results. "
with open(sys.argv[1], "w", encoding="utf-8") as f:
    f.write("# repeated long prefill -> decode -> long prefill -> decode\n")
    for s in (sent1, sent2):
        f.write("@prefix 4096\n")
        f.write((s * 430).strip() + "\n")
PY

echo "=== repeated transitions custom teacher run ==="
STRATA_NC_ENABLE_LOGIT_CAPTURE=1 STRATA_NC_LOGIT_CAPTURE_PATH="$OUT/reentry.logits" \
STRATA_NC_GPU_PLAN=1 timeout -k 10 300 "$BIN" --model "$MODEL" --gpus 2 --tp 2 \
  --ctx 8192 --chunk 4096 --mtp 0 --cuda-graph 0 --cpu-threads 32 --kv bf16 \
  --reasoning low --temp 0 --teacher-force-file "$OUT/phase_reentry_prompts.txt" \
  > "$OUT/reentry.out" 2> "$OUT/reentry.err"
RC=$?
echo "custom rc=$RC"
grep -aE '^\[nc-tp\]\[phase\] (prefill->decode resident|decode->prefill restored|resize)' "$OUT/reentry.err" | tail -20
EN=$(grep -ac 'prefill->decode resident' "$OUT/reentry.err" || true)
RE=$(grep -ac 'decode->prefill restored' "$OUT/reentry.err" || true)
BAD=$(grep -aciE 'illegal memory access|GPUVM|page fault|amdgpu.*(reset|timeout)|PERMISSION_FAULTS' "$OUT/reentry.err" || true)
echo "transitions enter_decode=$EN restore_prefill=$RE stderr_bad=$BAD"
if [ "$RC" -ne 0 ] || [ "$EN" -lt 2 ] || [ "$RE" -lt 1 ] || [ "$BAD" -ne 0 ]; then
  echo "CUSTOM REENTRY REGRESSION FAILED"; tail -30 "$OUT/reentry.err"; exit 1
fi

echo "=== 890-position teacher-forced suite, phase residency enabled ==="
rm -rf /tmp/phase6-reentry/suite
/home/decode/AI/.venv-strata/bin/python3 "$T/numerical_suite.py" \
  --reference "$BIN" --candidate "$BIN" \
  --workdir /tmp/phase6-reentry/suite --report "$OUT/numerics_phase6_reentry.json" \
  --chunk 4096 --skip-generation --no-reference-repeat \
  --env STRATA_NC_TP_SPILL=40 --env STRATA_NC_TP_SPILL_STAGE=12 \
  --env STRATA_NC_TP_PHASE_RESIDENT=1 --env STRATA_NC_TP_PHASE_POLICY=krater \
  --env STRATA_NC_TP_FAST_RELOAD=1 --env STRATA_NC_SPILL_DECODE_RING=1 \
  --reference-env STRATA_NC_GPU_PLAN=0 --candidate-env STRATA_NC_GPU_PLAN=1
SRC=$?
python3 - "$OUT/numerics_phase6_reentry.json" "$SRC" <<'PY' | tee "$OUT/summary.txt"
import json, sys
p, src = sys.argv[1], int(sys.argv[2])
d = json.load(open(p))
c = d["candidate_vs_reference"]["total"]
print("suite_rc", src, "positions", c["positions"], "ref_pos", d["reference_positions"], "cand_pos", d["candidate_positions"])
print("top1", c["top1_agreement"], "kl_mean", c["kl_ab_mean"], "kl_p99", c["kl_ab_p99"], "max_abs", c["abs_max"])
bad = src != 0 or c["positions"] != 890 or d["reference_positions"] != 890 or d["candidate_positions"] != 890
if bad: print("890-POSITION REGRESSION FAILED"); sys.exit(1)
PY
SUITE_RC=${PIPESTATUS[0]}
# Also check logs for journal-level GPUVM faults since start.
FAULTS=$(journalctl -k --since "$START" --no-pager 2>/dev/null | grep -Ei 'GPUVM|VM_L2_PROTECTION_FAULT|amdgpu.*(fault|reset|timeout|Recovery)|PERMISSION_FAULTS|device lost from bus' | tail -10 || true)
if [ -n "$FAULTS" ]; then echo "KERNEL GPU FAULTS DETECTED:"; echo "$FAULTS"; exit 1; fi
echo "kernel GPUVM/fault check: clean since $START"
[ "$SUITE_RC" -eq 0 ]
