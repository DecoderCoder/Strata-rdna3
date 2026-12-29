#!/usr/bin/env bash
# Freeze the Phase 11 baseline executable, revision, flags and environment.
set -euo pipefail
R=/home/decode/AI/strata-rdna3
SRC=$R/src-nemochonk
B=$R/build-nemochonk-phase-compact
O=$B/results-opt/phase11_3/baseline
mkdir -p "$O"
BIN=$B/strata-nemochonk-pr
if [ ! -f "$O/strata-nemochonk-pr.baseline-927e0b6a" ]; then
  cp -p "$BIN" "$O/strata-nemochonk-pr.baseline-927e0b6a"
fi
sha256sum "$O/strata-nemochonk-pr.baseline-927e0b6a" > "$O/SHA256SUMS"
sha256sum "$BIN" > "$O/live_binary_sha256.txt"
{
  echo "date_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "kernel=$(uname -srmo)"
  echo "rocm_release=$(cat /opt/rocm/.info/version 2>/dev/null || echo unknown)"
  echo "local_revision=b089021f"
  echo "branch=perf/nemochonk-phase"
  echo "build_dir=$B"
  echo "source_dir=$SRC"
  echo "baseline_binary=$O/strata-nemochonk-pr.baseline-927e0b6a"
  echo "baseline_sha256=$(sha256sum "$O/strata-nemochonk-pr.baseline-927e0b6a" | cut -d' ' -f1)"
  echo "source_nc_engine_tp_inc_sha256=$(sha256sum "$SRC/rdna3/nemochonk-tp/engine/src/nemochonk/nc_engine_tp.inc" | cut -d' ' -f1)"
  echo "source_nc_kernels_cu_sha256=$(sha256sum "$SRC/rdna3/nemochonk-tp/engine/src/nemochonk/nc_kernels.cu" | cut -d' ' -f1)"
  echo "source_nc_engine_hpp_sha256=$(sha256sum "$SRC/rdna3/nemochonk-tp/engine/src/nemochonk/nc_engine.hpp" | cut -d' ' -f1)"
  echo "source_nc_kernels_cuh_sha256=$(sha256sum "$SRC/rdna3/nemochonk-tp/engine/src/nemochonk/nc_kernels.cuh" | cut -d' ' -f1)"
  echo "source_hip_cmakelists_sha256=$(sha256sum "$SRC/rdna3/nemochonk-tp/engine/src/nemochonk/hip/CMakeLists.txt" | cut -d' ' -f1)"
} > "$O/metadata.txt"
grep -E 'CMAKE_BUILD_TYPE|CMAKE_CXX_COMPILER:|CMAKE_HIP_COMPILER:|CMAKE_HIP_FLAGS|CMAKE_CXX_FLAGS|CMAKE_HIP_ARCHITECTURES' "$B/CMakeCache.txt" > "$O/cmake_flags.txt" || true
cp "$B/results-opt/phase11/build_round_timing.sh" "$O/build_round_timing.sh" 2>/dev/null || true
cp "$B/results-opt/phase11/run_oracle_clean2.sh" "$O/run_oracle_clean2.sh" 2>/dev/null || true
grep -m1 -A8 '^build .*strata-nemochonk-pr:' "$B/build.ninja" > "$O/build_ninja_link_rule.txt" || true
printf 'LD_LIBRARY_PATH=/opt/rocm/core-10.2/lib:/opt/rocm/lib\nHIP_VISIBLE_DEVICES=0,1\n' > "$O/environment.txt"
cat "$O/metadata.txt"
cat "$O/SHA256SUMS"
