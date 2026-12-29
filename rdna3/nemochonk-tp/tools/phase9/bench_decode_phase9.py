#!/usr/bin/env python3
"""Alternating raw-decode benchmark for Phase 9 configurations A/B/C."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = "/home/decode/AI/strata-rdna3"
BUILD_REL = "build-nemochonk-phase-compact"
MODEL = "/home/decode/AI/models/NemoChonk-Nano-95B-A7B-Preview-Uncensored-GGUF/MXFP4_MOE"
TG_RE = re.compile(r"\[nc\] pp: (\d+) tok in ([\d.]+)s \(([\d.]+) tok/s\) \| tg: (\d+) tok in ([\d.]+)s \(([\d.]+) tok/s\)")
LOAD_RE = re.compile(r"\[nc\] Loaded TP=.*? in ([\d.]+)s.*?chunk=(\d+)")


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--pairs", type=int, default=3)
    ap.add_argument("--gen", type=int, nargs="+", default=[256, 1024])
    ap.add_argument("--chunk", type=int, default=192)
    ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--timeout", type=int, default=240)
    ap.add_argument("--variants", default="ABC")
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    variants = {
        "A": {"STRATA_NC_ATTN_WMMA": "0"},
        "B": {"STRATA_NC_ATTN_WMMA": "1"},
        "C": {"STRATA_NC_ATTN_WMMA": "1", "STRATA_NC_W2_COL": "1"},
    }
    names = list(args.variants)
    records = []
    for gen in args.gen:
        for p in range(1, args.pairs + 1):
            order = names if p % 2 == 1 else list(reversed(names))
            for name in order:
                env = {k: v for k, v in os.environ.items() if not k.startswith("STRATA_NC_")}
                env.update({
                    "LD_LIBRARY_PATH": "/opt/rocm/core-10.2/lib:/opt/rocm/lib",
                    "HIP_VISIBLE_DEVICES": "0,1", "GPU_MAX_HW_QUEUES": "8",
                    "STRATA_NO_ARENA_THP": "1", "STRATA_NC_DENSE_Q8": "1",
                    "STRATA_NC_DENSE_Q4": "1", "STRATA_NC_PROGRESS": "0",
                    "STRATA_NC_ENABLE_SPILL_STATS": "0", "STRATA_NC_Q4_WMMA_DECODE": "0",
                    "STRATA_NC_TP_SPILL": "0", "STRATA_NC_TP_SPILL_STAGE": "20",
                    "STRATA_NC_TP_PHASE_RESIDENT": "0", "STRATA_NC_GPU_PLAN": "1",
                })
                env.update(variants[name])
                tag = f"{name}_raw{gen}"
                run_dir = out_dir / tag
                run_dir.mkdir(parents=True, exist_ok=True)
                cmd = [args.bin, "--model", MODEL, "--ids", "1,21424", "--gen", str(gen),
                       "--gpus", "2", "--tp", "2", "--ctx", str(args.ctx),
                       "--chunk", str(args.chunk), "--mtp", "0", "--cuda-graph", "0",
                       "--cpu-threads", "32", "--reasoning", "low", "--temp", "0",
                       "--top-p", "1.0", "--seed", "42", "--kv", "bf16"]
                t0 = time.perf_counter()
                try:
                    pr = subprocess.run(cmd, cwd=str(Path(args.bin).parent), env=env,
                                        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                        timeout=args.timeout)
                    rc, out, err = pr.returncode, pr.stdout, pr.stderr
                    timed_out = False
                except subprocess.TimeoutExpired as e:
                    rc, out, err = 124, e.stdout or b"", e.stderr or b""
                    timed_out = True
                wall = time.perf_counter() - t0
                (run_dir / "run.out").write_bytes(out)
                (run_dir / "run.err").write_bytes(err)
                (run_dir / "command.json").write_text(json.dumps({"cmd": cmd, "env": env}, indent=2) + "\n")
                stdout = out.decode("utf-8", "replace")
                stderr = err.decode("utf-8", "replace")
                m = TG_RE.search(stderr)
                ml = LOAD_RE.search(stderr)
                rec = {
                    "variant": name, "gen": gen, "pair": p, "tag": tag, "rc": rc,
                    "timed_out": timed_out, "wall_s": round(wall, 3),
                    "binary_sha256": sha256(args.bin),
                    "load_s": float(ml.group(1)) if ml else None,
                    "actual_chunk": int(ml.group(2)) if ml else None,
                    "pp_tokens": int(m.group(1)) if m else None,
                    "pp_s": float(m.group(2)) if m else None,
                    "tg_tokens": int(m.group(4)) if m else None,
                    "tg_s": float(m.group(5)) if m else None,
                    "decode_tps": float(m.group(6)) if m else None,
                    "output_sha256": hashlib.sha256(stdout.encode()).hexdigest(),
                    "output_bytes": len(stdout),
                }
                print(json.dumps(rec, ensure_ascii=False), flush=True)
                records.append(rec)
    summary = {"binary_sha256": sha256(args.bin), "records": records, "variants": {}}
    for gen in args.gen:
        for name in names:
            vals = sorted(r["decode_tps"] for r in records
                          if r["variant"] == name and r["gen"] == gen and r["decode_tps"] is not None)
            summary["variants"][f"{name}_raw{gen}"] = {
                "runs": len(vals), "median": vals[len(vals)//2] if vals else None,
                "min": vals[0] if vals else None, "max": vals[-1] if vals else None,
                "values": vals,
            }
    (out_dir / "results.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(summary["variants"], indent=2))
    return 0 if all(r["rc"] == 0 for r in records) else 1


if __name__ == "__main__":
    raise SystemExit(main())
