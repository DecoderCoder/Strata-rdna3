#!/usr/bin/env bash
for p in /home/decode/AI/.venv-strata/bin/python3 /home/decode/AI/strata-rdna3/.venv/bin/python3 /home/decode/*/bin/python3 /home/decode/.venv/bin/python3 /opt/rocm/.venv/bin/python3 /usr/bin/python3; do
  [ -x "$p" ] || continue
  if "$p" -c 'import numpy' 2>/dev/null; then echo "NUMPY $p"; fi
done
find /home/decode -maxdepth 4 -type f -name 'python3*' 2>/dev/null | head -20
