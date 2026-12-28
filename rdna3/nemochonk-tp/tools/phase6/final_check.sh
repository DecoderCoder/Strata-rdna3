#!/usr/bin/env bash
set -uo pipefail
B=/home/decode/AI/strata-rdna3/build-nemochonk-phase-compact
cd "$B"
echo "=== disk ==="
df -h / | tail -1
echo "=== temp ==="
du -sh /tmp/* 2>/dev/null | sort -h | tail -6 || true
echo "=== binary ==="
sha256sum strata-nemochonk-pr results-opt/phase6/ref-phase5-corrected-aliasfix results-opt/phase6/ref-phase5-4fdb3674 | tee results-opt/phase6/final_binary_sha256.txt
echo "=== rocm-smi ==="
/opt/rocm/bin/rocm-smi --showtemp --showmeminfo vram 2>/dev/null | grep -E 'Temperature|VRAM Total' || true
echo "=== kernel faults current boot ==="
journalctl -k -b --no-pager | grep -Ei 'GPUVM|VM_L2_PROTECTION_FAULT|PERMISSION_FAULTS|device lost from bus|GPU Recovery Failed|ring .*timeout|PCIe Bus Error' | tail -12 || echo none
echo "=== running engine/server processes ==="
pgrep -af 'strata-nemochonk-pr|strata-nemochonk-server|strata-server|strata_cli|run.py' | grep -v pgrep || echo none
echo "=== final ctest tail ==="
tail -12 results-opt/phase6/ctest_final.log
