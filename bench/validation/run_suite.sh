#!/usr/bin/env bash
# Run the benchmark suite for one config: start serve, run bench_suite.py, stop serve.
# Usage: run_suite.sh CONFIG_NAME [CONTEXTS] [ITERS] [WORKLOADS] [MAXCTX]
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
NAME="${1:?config name}"
CONTEXTS="${2:-4096,16384,32768,65536,131072,262144,524288,1048576}"
ITERS="${3:-3}"
WORKLOADS="${4:-nl,code}"
MAXCTX="${5:-1048576}"
export LD_LIBRARY_PATH=/opt/rocm/lib
bash "$ROOT/scripts/serve_stop.sh" "$NAME" >/dev/null 2>&1
rm -f "$ROOT/logs/ready-$NAME.json"
bash "$ROOT/scripts/serve_start.sh" "$NAME" 8099
python3 "$ROOT/scripts/bench_suite.py" --config "$NAME" --contexts "$CONTEXTS" --iters "$ITERS" \
  --workloads "$WORKLOADS" --max-ctx "$MAXCTX" --out "$ROOT/logs/suite-$NAME.json"
RC=$?
bash "$ROOT/scripts/serve_stop.sh" "$NAME" >/dev/null 2>&1
echo "SUITE_RC=$RC config=$NAME"