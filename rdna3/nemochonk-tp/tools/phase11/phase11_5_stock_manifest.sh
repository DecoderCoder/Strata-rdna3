#!/usr/bin/env bash
# Phase 11.5 reproducible manifest: binary/source/model hashes, GPU state and exact run recipes.
set -euo pipefail
R=/home/decode/AI/strata-rdna3
SRC=$R/src-nemochonk
B=$R/build-nemochonk-phase-compact
O=${1:-$B/results-opt/phase11_5_stock}
PACK=${STOCK_PACK:-/home/decode/AI/models/Krater-Mistral-5-Nano-Basalt/Mistral-5-Nano-Preview-MXFP4.basalt}
SIDE=${STOCK_SIDE:-$PACK.mtp}
BASELINE=$O/baseline/strata-nemochonk-pr.baseline-07ccd9ab
mkdir -p "$O/baseline" "$O/health" "$O/inspection" "$O/logs"
{
  echo "date_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "host=$(hostname)"
  echo "kernel=$(uname -srmo)"
  echo "rocm=$(cat /opt/rocm/core-10.2/.info/version 2>/dev/null || cat /opt/rocm/.info/version 2>/dev/null || echo unknown)"
  echo "local_head=$(git -C /mnt/d/LLM/Strata/Strata-rdna3 rev-parse HEAD 2>/dev/null || echo see-local-git)"
  echo "source_dir=$SRC"
  echo "build_dir=$B"
  echo "baseline_binary=$BASELINE sha256=$(sha256sum "$BASELINE" | cut -d' ' -f1)"
  echo "live_binary=$B/strata-nemochonk-pr sha256=$(sha256sum "$B/strata-nemochonk-pr" | cut -d' ' -f1)"
  echo "pack=$PACK bytes=$(stat -c%s "$PACK") sha256=$(sha256sum "$PACK" | cut -d' ' -f1)"
  echo "sidecar=$SIDE bytes=$(stat -c%s "$SIDE") sha256=$(sha256sum "$SIDE" | cut -d' ' -f1)"
  echo "uncensored_gguf=/home/decode/AI/models/NemoChonk-Nano-95B-A7B-Preview-Uncensored-GGUF/MXFP4_MOE"
  for f in nc_basalt.hpp nc_gguf.hpp nc_config.hpp nc_tekken.hpp nc_engine.cu nc_engine_tp.inc hip/CMakeLists.txt hip/nc_basalt_test.cpp hip/nc_basalt_inspect.cpp; do
    echo "source_sha256 $f $(sha256sum "$SRC/rdna3/nemochonk-tp/engine/src/nemochonk/$f" | cut -d' ' -f1)"
  done
  echo "gpu_count=$(rocminfo 2>/dev/null | grep -c 'Name: *gfx1100' || true)"
  echo "gpu_vbios=$(rocm-smi --showproductinfo 2>/dev/null | grep -E 'VBIOS version' | tr '\n' ';' || true)"
  echo "initial_health=$O/health/health_initial.txt"
} > "$O/manifest.txt"
cat "$O/manifest.txt"
