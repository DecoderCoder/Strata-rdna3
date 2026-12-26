#!/usr/bin/env bash
# NemoChonk TP=2 launcher + telemetry bridge.
# The gfx1100 TP engine binary is built outside this repo from the NemoChonk TP branch;
# set STRATA_NC_BIN / STRATA_NC_MODEL when the defaults do not match your install.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
UP="${STRATA_NC_ROOT:-/home/decode/AI/strata-upstream}"
BIN="${STRATA_NC_BIN:-$UP/build-tp-hip/strata-nemochonk-pr}"
MODEL="${STRATA_NC_MODEL:-/home/decode/AI/models/NemoChonk-Nano-95B-A7B-Preview-Uncensored-GGUF/MXFP4_MOE}"
LOG="${STRATA_NC_LOG:-$UP/nc-tp-server.log}"
PIDF="${STRATA_NC_PID:-$UP/nc-tp-server.pid}"
UI="${STRATA_NC_UI:-$SCRIPT_DIR/serve_strata_ui.py}"
UILOG="${STRATA_NC_UI_LOG:-$UP/strata-ui.log}"
UIPIDF="${STRATA_NC_UI_PID:-$UP/strata-ui.pid}"
PY="${STRATA_NC_PYTHON:-$UP/strata-control/python/bin/python3}"
ENGINE_HOST="${STRATA_NC_ENGINE_HOST:-127.0.0.1}"
ENGINE_PORT="${STRATA_NC_ENGINE_PORT:-8091}"
UI_HOST="${STRATA_NC_UI_HOST:-0.0.0.0}"
UI_PORT="${STRATA_NC_UI_PORT:-8090}"
export LD_LIBRARY_PATH=/opt/rocm/core-10.2/lib:/opt/rocm/lib:${LD_LIBRARY_PATH:-}
export HIP_VISIBLE_DEVICES="${HIP_VISIBLE_DEVICES:-0,1}" GPU_MAX_HW_QUEUES="${GPU_MAX_HW_QUEUES:-8}" STRATA_NO_ARENA_THP="${STRATA_NO_ARENA_THP:-1}"
export STRATA_NC_DENSE_Q8="${STRATA_NC_DENSE_Q8:-1}" STRATA_NC_DENSE_Q4="${STRATA_NC_DENSE_Q4:-1}"
export STRATA_NC_TP_SPILL="${STRATA_NC_TP_SPILL:-0}" STRATA_NC_TP_SPILL_STAGE="${STRATA_NC_TP_SPILL_STAGE:-20}"
export STRATA_UI_UPSTREAM_HOST="$ENGINE_HOST" STRATA_UI_UPSTREAM_PORT="$ENGINE_PORT"
case "${1:-status}" in
  start)
    if [ -f "$PIDF" ] && kill -0 "$(cat "$PIDF")" 2>/dev/null; then echo "engine already running pid $(cat "$PIDF")"; else
      nohup setsid "$BIN" --model "$MODEL" --port "$ENGINE_PORT" --host "$ENGINE_HOST" --gpus 2 --tp 2 \
        --ctx 8192 --chunk 128 --mtp 0 --cuda-graph 0 \
        --cpu-threads 32 --served-model-name nemochonk-nano-95b-a7b-uncensored --reasoning low > "$LOG" 2>&1 < /dev/null &
      echo $! > "$PIDF"; echo "started engine pid $(cat "$PIDF") on ${ENGINE_HOST}:${ENGINE_PORT}"
    fi
    if [ -f "$UIPIDF" ] && kill -0 "$(cat "$UIPIDF")" 2>/dev/null; then echo "UI already running pid $(cat "$UIPIDF")"; else
      nohup setsid "$PY" "$UI" "$UI_HOST" "$UI_PORT" > "$UILOG" 2>&1 < /dev/null &
      echo $! > "$UIPIDF"; echo "started Strata UI proxy pid $(cat "$UIPIDF") on ${UI_HOST}:${UI_PORT}"
    fi
    ;;
  stop)
    for pair in "$UIPIDF" "$PIDF"; do
      if [ -f "$pair" ]; then p=$(cat "$pair"); if kill -0 "$p" 2>/dev/null; then kill -TERM "$p" || true; fi; fi
    done
    ;;
  status)
    ok=1
    if [ -f "$PIDF" ] && kill -0 "$(cat "$PIDF")" 2>/dev/null; then echo "engine running pid $(cat "$PIDF") on ${ENGINE_HOST}:${ENGINE_PORT}"; else echo "engine not running"; ok=0; fi
    if [ -f "$UIPIDF" ] && kill -0 "$(cat "$UIPIDF")" 2>/dev/null; then echo "UI running pid $(cat "$UIPIDF") on ${UI_HOST}:${UI_PORT}"; else echo "UI not running"; ok=0; fi
    if [ "$ok" = 1 ]; then curl -sf "http://${ENGINE_HOST}:${UI_PORT}/v1/models"; echo; else exit 1; fi
    ;;
  *) echo "usage: $0 start|stop|status"; exit 2;;
esac