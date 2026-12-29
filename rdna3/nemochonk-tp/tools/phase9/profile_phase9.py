#!/usr/bin/env python3
"""Write a bounded rocprofv3 trace for a selected Phase 9 workload."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path("/home/decode/AI/strata-rdna3")
BUILD = ROOT / "build-nemochonk-phase-compact"
MODEL = Path("/home/decode/AI/models/NemoChonk-Nano-95B-A7B-Preview-Uncensored-GGUF/MXFP4_MOE")
PROMPT = ROOT / "src-nemochonk/rdna3/nemochonk-tp/tools/fixtures/krater/prompts/hamburg_prompt.txt"
EPROF = ROOT / "src-nemochonk/rdna3/nemochonk-tp/tools/nemochonk.eprof.mixed"

BASE_ENV = {
    "LD_LIBRARY_PATH": "/opt/rocm/core-10.2/lib:/opt/rocm/lib",
    "HIP_VISIBLE_DEVICES": "0,1", "GPU_MAX_HW_QUEUES": "8", "STRATA_NO_ARENA_THP": "1",
    "STRATA_NC_DENSE_Q8": "1", "STRATA_NC_DENSE_Q4": "1", "STRATA_NC_PROGRESS": "0",
    "STRATA_NC_Q4_WMMA_DECODE": "0", "STRATA_NC_ENABLE_SPILL_STATS": "0",
    "STRATA_NC_TP_SPILL": "46", "STRATA_NC_TP_SPILL_STAGE": "16",
    "STRATA_NC_SPILL_DECODE_RING": "1", "STRATA_NC_TP_PHASE_RESIDENT": "1",
    "STRATA_NC_TP_PHASE_POLICY": "krater", "STRATA_NC_TP_FAST_RELOAD": "1",
    "STRATA_NC_GPU_PLAN": "1", "STRATA_NC_ATTN_WMMA": "1", "STRATA_NC_W2_COL": "1",
}


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--workload", choices=("hamburg", "raw", "resident", "chat"), default="hamburg")
    ap.add_argument("--bin", type=Path, default=BUILD / "strata-nemochonk-pr")
    ap.add_argument("--out-dir", type=Path, default=BUILD / "results-opt/phase9/profiles")
    ap.add_argument("--chunk", type=int, default=8192)
    ap.add_argument("--spill", type=int, default=46)
    ap.add_argument("--stage", type=int, default=16)
    ap.add_argument("--ctx", type=int, default=32768)
    ap.add_argument("--gen", type=int, default=4)
    ap.add_argument("--pp", type=int, default=0)
    ap.add_argument("--reasoning", default="low")
    ap.add_argument("--w2col", type=int, default=1)
    ap.add_argument("--attn-wmma", type=int, default=1)
    ap.add_argument("--timeout", type=float, default=900.0)
    ap.add_argument("--env", action="append", default=[])
    a = ap.parse_args()
    run = a.out_dir / a.tag
    run.mkdir(parents=True, exist_ok=True)
    exe = a.bin.resolve()
    env = {k: v for k, v in __import__("os").environ.items() if not k.startswith("STRATA_NC_")}
    env.update(BASE_ENV)
    env["STRATA_NC_TP_SPILL"] = str(a.spill)
    env["STRATA_NC_TP_SPILL_STAGE"] = str(a.stage)
    env["STRATA_NC_ATTN_WMMA"] = str(a.attn_wmma)
    if a.w2col:
        env["STRATA_NC_W2_COL"] = "1"
    else:
        env.pop("STRATA_NC_W2_COL", None)
    for item in a.env:
        k, v = item.split("=", 1)
        env[k] = v
    common = [str(exe), "--model", str(MODEL), "--gpus", "2", "--tp", "2",
              "--ctx", str(a.ctx), "--chunk", str(a.chunk), "--mtp", "0",
              "--cuda-graph", "0", "--cpu-threads", "32", "--kv", "bf16"]
    if a.workload == "raw":
        common += ["--ids", "1,21424", "--gen", str(max(a.gen, 128)),
                   "--reasoning", "low", "--temp", "0", "--top-p", "1.0"]
        env["STRATA_NC_TP_SPILL"] = "0"
        env["STRATA_NC_TP_PHASE_RESIDENT"] = "0"
    elif a.pp > 0:
        common += ["--bench", "--pp", str(a.pp), "--tg", "0", "--repeats", "1",
                   "--reasoning", a.reasoning, "--temp", "0", "--top-p", "1.0"]
        if a.workload == "resident":
            env["STRATA_NC_TP_SPILL"] = "0"
            env["STRATA_NC_TP_PHASE_RESIDENT"] = "0"
    elif a.workload == "resident":
        common += ["--chat", PROMPT.read_text(encoding="utf-8"), "--gen", str(a.gen),
                   "--reasoning", a.reasoning, "--temp", "0", "--top-p", "1.0",
                   "--expert-profile", str(EPROF)]
        env["STRATA_NC_TP_SPILL"] = "0"
        env["STRATA_NC_TP_PHASE_RESIDENT"] = "0"
    elif a.workload == "chat":
        common += ["--chat", "Say hello in one short sentence.", "--gen", str(a.gen),
                   "--reasoning", a.reasoning, "--temp", "0", "--top-p", "1.0"]
        env["STRATA_NC_TP_SPILL"] = "0"
        env["STRATA_NC_TP_PHASE_RESIDENT"] = "0"
    else:
        common += ["--chat", PROMPT.read_text(encoding="utf-8"), "--gen", str(a.gen),
                   "--reasoning", a.reasoning, "--temp", "0", "--top-p", "1.0",
                   "--expert-profile", str(EPROF)]
    meta = {
        "tag": a.tag, "workload": a.workload,
        "binary": str(exe), "binary_sha256": sha(exe),
        "config": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()},
        "env": {k: v for k, v in env.items() if k.startswith(("STRATA_NC_", "HIP_VISIBLE", "GPU_MAX", "LD_LIBRARY"))},
    }
    (run / "command.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    rp = ["/opt/rocm/bin/rocprofv3", "--kernel-trace", "--memory-copy-trace",
          "--output-format", "csv", "--output-directory", str(run), "-o", "trace", "--", *common]
    with (run / "run.out").open("wb") as fo, (run / "run.err").open("wb") as fe:
        try:
            rc = subprocess.run(rp, env=env, cwd=str(exe.parent), stdout=fo, stderr=fe,
                                timeout=a.timeout).returncode
        except subprocess.TimeoutExpired:
            rc = 124
    print(f"rc={rc} dir={run}")
    return 0 if rc == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
