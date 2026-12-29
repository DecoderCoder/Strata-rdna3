#!/usr/bin/env bash
# Final Phase 10 safety/telemetry snapshot (no production services started).
set -euo pipefail
R=/home/decode/AI/strata-rdna3
B=$R/build-nemochonk-phase-compact
OUT=$B/results-opt/phase10/final_hardware_state.txt
{
  echo "== time =="
  date -u +%FT%TZ
  echo "== disk =="
  df -h "$R" | tail -1
  echo "== memory =="
  free -h | head -2
  echo "== binary sha256 =="
  sha256sum "$B/strata-nemochonk-pr"
  echo "== gpu telemetry =="
  rocm-smi --showid --showtemp --showuse --showpower --showmemuse 2>&1 || true
  echo "== processes =="
  pgrep -af 'strata-nemochonk|nemochonk' || true
  echo "== listening services =="
  ss -ltnp 2>/dev/null | grep -Ei 'strata|nemochonk|8080|8085|8000|3001' || true
  echo "== kernel fault journal since Phase 10 start =="
  journalctl -k --since "2026-12-29 02:09:00" --no-pager 2>/dev/null | \
    grep -Ei 'amdgpu.*(fault|reset|error)|GPUVM|ring gfx.*timeout|device lost|AER' | tail -40 || true
  echo "== recent kernel journal tail =="
  journalctl -k --since "2026-12-29 02:09:00" --no-pager 2>/dev/null | tail -5 || true
} > "$OUT" 2>&1
cat "$OUT"
