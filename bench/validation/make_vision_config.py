#!/usr/bin/env python3
"""Create a vision-enabled modified Q8 config (512K) for the vision correctness test."""
import json
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
CFG = ROOT/"data/configs"
c = json.loads((CFG/"bench-mod-q8-512k.json").read_text())
if "--vision" not in c["args"]:
    c["args"].append("--vision")
c["vision"] = {
    "exe": "/home/decode/AI/strata-jordan/strata-qwen4/build-vision/bin/strata-vision",
    "mmproj": "/home/decode/AI/models/Qwen4-35B-A3B-abliterated/mmproj-BF16.gguf",
    "model": "/home/decode/AI/models/Qwen4-35B-A3B-abliterated/UD-Q8_K_XL/Qwen4-35B-A3B-abliterated-UD-Q8_K_XL-00001-of-00002.gguf",
    "gpu": False, "threads": 32, "max_tokens": 2048,
}
c["log"] = str(ROOT/"logs"/"bench-mod-q8-vision.engine.log")
(CFG/"bench-mod-q8-vision.json").write_text(json.dumps(c, indent=1))
print("wrote bench-mod-q8-vision.json")