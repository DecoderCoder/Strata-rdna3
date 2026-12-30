#!/usr/bin/env python3
"""Phase 11.9 Hamburg 24,287-token prefill/transition check (CLI, one fresh load)."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import time

ROOT = "/home/decode/AI/strata-rdna3"
BUILD = ROOT + "/build-nemochonk-phase-compact"
MODEL = "/home/decode/AI/models/NemoChonk-Nano-95B-A7B-Preview-Uncensored-GGUF/MXFP4_MOE"
EPROF = ROOT + "/src-nemochonk/rdna3/nemochonk-tp/tools/nemochonk.eprof.mixed"
PROMPT = ROOT + "/src-nemochonk/rdna3/nemochonk-tp/tools/fixtures/krater/prompts/hamburg_prompt.txt"
PP_RE = re.compile(r"\[nc\] pp: (\d+) tok in ([\d.]+)s \(([\d.]+) tok/s\) \| tg: (\d+) tok in ([\d.]+)s \(([\d.]+) tok/s\)")
TR_RE = re.compile(r"prefill->decode resident total_ms=([0-9.]+)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tag")
    ap.add_argument("--binary", default=BUILD + "/strata-nemochonk-pr")
    ap.add_argument("--out-dir", default=BUILD + "/results-opt/phase11_9/hamburg")
    ap.add_argument("--gen", type=int, default=256)
    ap.add_argument("--env", action="append", default=[])
    args = ap.parse_args()
    out = Path(args.out_dir) / args.tag
    out.mkdir(parents=True, exist_ok=True)
    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": os.environ.get("HOME", "/home/decode"),
           "LANG": "C.UTF-8", "LD_LIBRARY_PATH": "/opt/rocm/core-10.2/lib:/opt/rocm/lib",
           "HIP_VISIBLE_DEVICES": "0,1",
           "STRATA_NC_TP_SPILL": "46", "STRATA_NC_TP_SPILL_STAGE": "16",
           "STRATA_NC_SPILL_DECODE_RING": "1",
           "STRATA_NC_TP_PHASE_RESIDENT": "1", "STRATA_NC_TP_PHASE_POLICY": "krater",
           "STRATA_NC_TP_FAST_RELOAD": "1", "STRATA_NC_GPU_PLAN": "1"}
    for item in args.env:
        k, v = item.split("=", 1)
        env[k] = v
    prompt = Path(PROMPT).read_text(encoding="utf-8")
    cmd = [args.binary, "--model", MODEL, "--chat", prompt, "--gen", str(args.gen),
           "--gpus", "2", "--tp", "2", "--ctx", "32768", "--chunk", "8192",
           "--mtp", "0", "--cuda-graph", "0", "--cpu-threads", "32",
           "--reasoning", "high", "--temp", "0", "--top-p", "1.0", "--min-p", "0.005",
           "--top-k", "0", "--seed", "42", "--kv", "bf16",
           "--expert-profile", EPROF, "--profile", "C"]
    t0 = time.perf_counter()
    pr = subprocess.run(cmd, cwd=BUILD, env=env, stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE, timeout=420)
    wall = time.perf_counter() - t0
    (out / "run.out").write_bytes(pr.stdout)
    (out / "run.err").write_bytes(pr.stderr)
    err = pr.stderr.decode("utf-8", "replace")
    out_text = pr.stdout.decode("utf-8", "replace")
    m = PP_RE.search(err)
    tr = TR_RE.search(err)
    rec = {"tag": args.tag, "binary": args.binary, "rc": pr.returncode, "wall_s": round(wall, 3),
           "prompt_tokens": int(m.group(1)) if m else None,
           "internal_prefill_s": float(m.group(2)) if m else None,
           "prefill_tps": float(m.group(3)) if m else None,
           "tg_tokens": int(m.group(4)) if m else None,
           "tg_s": float(m.group(5)) if m else None,
           "decode_tps": float(m.group(6)) if m else None,
           "transition_ms": float(tr.group(1)) if tr else None,
           "stdout_sha256": __import__("hashlib").sha256(pr.stdout).hexdigest(),
           "strict_34236": "34236" in out_text,
           "env": {k: v for k, v in env.items() if k.startswith(("STRATA_NC_", "HIP_VISIBLE"))}}
    (out / "result.json").write_text(json.dumps(rec, indent=2))
    print(json.dumps(rec))


if __name__ == "__main__":
    main()
