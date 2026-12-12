#!/usr/bin/env bash
set -u
echo "=== vision exes ==="
for v in /home/decode/AI/strata-jordan/strata-qwen4/build-vision/bin/strata-vision /home/decode/AI/strata-qwen4/build-vision/bin/strata-vision; do
  if [ -x "$v" ]; then echo "OK $v"; else echo "MISSING $v"; fi
done
echo "=== mmproj ==="
ls -la /home/decode/AI/models/Qwen4-35B-A3B-abliterated/mmproj-BF16.gguf 2>/dev/null | awk '{print $5, $9}'
echo "=== PIL ==="
/home/decode/AI/strata-rdna3/.venv/bin/python -c 'import PIL; print("PIL-ok", PIL.__version__)' 2>&1 | head -1
echo "=== convert ==="
command -v convert || echo no-convert