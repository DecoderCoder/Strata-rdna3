#!/usr/bin/env bash
# HTTP/SSE client-side timing and correctness suite against a temporary built-in
# server on loopback port 18086 (always stopped by trap; no production service).
set -u
R=/home/decode/AI/strata-rdna3
B=$R/build-nemochonk-phase-compact
BIN=$B/strata-nemochonk-pr
MODEL=$R/shared-models/NemoChonk-Nano-95B-A7B-Preview-Uncensored-GGUF/MXFP4_MOE
H10=$R/shared-models/NemoChonk-MTP-EAGLE3-v10.gguf
EPROF=$R/src-nemochonk/rdna3/nemochonk-tp/tools/nemochonk.eprof.mixed
T=$R/src-nemochonk/rdna3/nemochonk-tp/tools/phase11
OUT=${OUT_DIR:-$B/results-opt/phase11_4/http_sse}
PORT=${PORT:-18086}
mkdir -p "$OUT"
export LD_LIBRARY_PATH=/opt/rocm/core-10.2/lib:/opt/rocm/lib
export HIP_VISIBLE_DEVICES=0,1
export STRATA_NC_TP_SPILL=40 STRATA_NC_TP_SPILL_STAGE=10 STRATA_NC_SPILL_DECODE_RING=1
export STRATA_NC_EAGLE3=1 STRATA_NC_VERIFY_DIRECT=1
unset STRATA_NC_T1_CONSISTENT STRATA_NC_MTP_ROUND_TIMING STRATA_NC_MTP_POLICY_TRACE STRATA_NC_MTP_POLICY_FORCE STRATA_NC_SPEC_ORACLE_FILE STRATA_NC_SPEC_ORACLE_MODE
"$BIN" --model "$MODEL" --gpus 2 --tp 2 --ctx 8192 --chunk 192 --kv bf16 --profile C \
  --reasoning none --temp 0 --top-p 1.0 --min-p 0.005 --top-k 0 --seed 42 --cuda-graph 0 --cpu-threads 32 \
  --expert-profile "$EPROF" --mtp 1 --mtp-gguf "$H10" --mtp-depth 5 --mtp-adaptive 0 \
  --mtp-policy auto --lookup 3 --lookup-max-t 5 --mtp-sample 1 --port "$PORT" --host 127.0.0.1 \
  --served-model-name strata >"$OUT/server.out" 2>"$OUT/server.err" &
SPID=$!
cleanup() {
  kill -TERM "$SPID" 2>/dev/null || true
  sleep 1
  kill -KILL "$SPID" 2>/dev/null || true
  wait "$SPID" 2>/dev/null || true
}
trap cleanup EXIT
READY=0
for i in $(seq 1 120); do
  if ! kill -0 "$SPID" 2>/dev/null; then break; fi
  if curl -fsS --max-time 2 "http://127.0.0.1:$PORT/health" >"$OUT/health.json" 2>/dev/null; then READY=1; break; fi
  sleep 1
done
echo "ready=$READY"
if [ "$READY" != "1" ]; then tail -80 "$OUT/server.err"; exit 1; fi
python3 "$T/phase11_4_http.py" --port "$PORT" --model strata --workload english --gen 64 \
  --stream 1 --repeat 2 --out "$OUT/english_prefix_repeat.json" >"$OUT/english_prefix_repeat.log" 2>&1 || exit 1
python3 "$T/phase11_4_http.py" --port "$PORT" --model strata \
  --prompt-text "Explain why the sky is blue in two sentences." --gen 16 \
  --stream 1 --out "$OUT/prefix_miss.json" >"$OUT/prefix_miss.log" 2>&1 || exit 1
python3 "$T/phase11_4_http.py" --port "$PORT" --model strata \
  --prompt-text "Write a long detailed essay about speculative decoding." --gen 256 \
  --stream 1 --cancel-after-events 8 --out "$OUT/cancel.json" >"$OUT/cancel.log" 2>&1 || exit 1
python3 "$T/phase11_4_http.py" --port "$PORT" --model strata \
  --prompt-text "Explain GPU kernels in one short sentence." --gen 8 \
  --stream 1 --out "$OUT/maxlen.json" >"$OUT/maxlen.log" 2>&1 || exit 1
python3 "$T/phase11_4_http.py" --port "$PORT" --model strata \
  --prompt-text "Output only this exact phrase repeatedly with no extra words: red green blue yellow red green blue yellow red green blue yellow." \
  --gen 48 --stream 1 --stop blue --out "$OUT/stop.json" >"$OUT/stop.log" 2>&1 || exit 1
journalctl -k -b --utc -o short-iso --no-pager \
  -g 'device lost from bus|ring .*timeout|GPU Recovery Failed|GPU reset|PCIe Bus Error|DPC: containment event' | tail -10 || true
