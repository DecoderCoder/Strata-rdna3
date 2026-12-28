#!/usr/bin/env python3
"""Compare first-token logits on the frozen real Hamburg prompt under Phase 5 configs."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

TOOLS = Path("/home/decode/AI/strata-rdna3/src-nemochonk/rdna3/nemochonk-tp/tools")
sys.path.insert(0, str(TOOLS))
from krater_fixtures import load_fixtures
import numerical_suite as ns

ROOT = Path("/home/decode/AI/strata-rdna3")
BUILD = ROOT / "build-nemochonk-phase-compact"
REF = BUILD / "results-opt/phase6/ref-phase5-4fdb3674"
PROFILE = TOOLS / "nemochonk.eprof.mixed"
MODEL = Path("/home/decode/AI/models/NemoChonk-Nano-95B-A7B-Preview-Uncensored-GGUF/MXFP4_MOE")

COMMON = {
    "LD_LIBRARY_PATH": ns.ROCM_LD,
    "HIP_VISIBLE_DEVICES": "0,1", "GPU_MAX_HW_QUEUES": "8", "STRATA_NO_ARENA_THP": "1",
    "STRATA_NC_DENSE_Q8": "1", "STRATA_NC_DENSE_Q4": "1", "STRATA_NC_PROGRESS": "0",
    "STRATA_NC_Q4_WMMA_DECODE": "0", "STRATA_NC_ENABLE_SPILL_STATS": "0",
}
CONFIGS = {
    "c4096_s40": dict(chunk=4096, spill=40, stage=12, phase=1, extra={}),
    "c2048_s20": dict(chunk=2048, spill=20, stage=10, phase=1, extra={}),
    "c4096_s40_sibling": dict(chunk=4096, spill=40, stage=12, phase=1, extra={}),
    "mode3": dict(chunk=4096, spill=40, stage=12, phase=1,
                  extra={"STRATA_NC_PREFILL_KERNEL": "fp16_tile128",
                         "STRATA_NC_MOE_TILE128_MIN_COUNT": "0"}),
    "mode4": dict(chunk=4096, spill=40, stage=12, phase=1,
                  extra={"STRATA_NC_PREFILL_KERNEL": "fp16_tile128_unrounded",
                         "STRATA_NC_MOE_TILE128_MIN_COUNT": "0"}),
    "cpu_plan": dict(chunk=4096, spill=40, stage=12, phase=1,
                     extra={"STRATA_NC_GPU_PLAN": "0"}),
    "gpu_plan": dict(chunk=4096, spill=40, stage=12, phase=1,
                     extra={"STRATA_NC_GPU_PLAN": "1"}),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", default="c4096_s40,c2048_s20,mode3,mode4")
    ap.add_argument("--out", type=Path, default=BUILD / "results-opt/phase6/real_logits")
    ap.add_argument("--short", action="store_true", help="use the ~240-token English suite prompt")
    ap.add_argument("--bin", type=Path, default=REF)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.short:
        prompt = ns.prompt_set()[0][1]
    else:
        prompt = load_fixtures()["read"]["prompt"]
    print(f"prompt_bytes={len(prompt.encode())}", flush=True)
    runs = []
    for name in [x.strip() for x in args.configs.split(",") if x.strip()]:
        cfg = CONFIGS[name]
        d = args.out / name
        d.mkdir(parents=True, exist_ok=True)
        env = {k: v for k, v in os.environ.items() if not k.startswith("STRATA_NC_")}
        env.update(COMMON)
        env.update({
            "STRATA_NC_TP_SPILL": str(cfg["spill"]),
            "STRATA_NC_TP_SPILL_STAGE": str(cfg["stage"]),
            "STRATA_NC_TP_PHASE_RESIDENT": str(cfg["phase"]),
            "STRATA_NC_TP_PHASE_POLICY": "krater",
            "STRATA_NC_TP_FAST_RELOAD": "1",
            "STRATA_NC_SPILL_DECODE_RING": "1",
        })
        env.update(cfg["extra"])
        cmd = [
            str(args.bin), "--model", str(MODEL), "--chat", prompt, "--gen", "1",
            "--gpus", "2", "--tp", "2", "--ctx", "32768", "--chunk", str(cfg["chunk"]),
            "--mtp", "0", "--cuda-graph", "0", "--cpu-threads", "32",
            "--reasoning", "low", "--temp", "0", "--top-p", "1.0", "--kv", "bf16",
            "--expert-profile", str(PROFILE), "--dump-taps", str(d),
        ]
        t0 = time.time()
        with (d / "run.out").open("wb") as fo, (d / "run.err").open("wb") as fe:
            import subprocess
            proc = subprocess.run(cmd, cwd=str(BUILD), env=env, stdout=fo, stderr=fe, timeout=300)
        wall = time.time() - t0
        logits_path = d / "last_logits.bin"
        if proc.returncode != 0 or not logits_path.exists():
            print(f"[{name}] FAILED rc={proc.returncode} wall={wall:.1f}s", flush=True)
            continue
        x = np.fromfile(logits_path, dtype="<f4").astype(np.float64)
        print(f"[{name}] wall={wall:.1f}s logits={x.size}", flush=True)
        runs.append({"tag": name, "logits": x, "wall": wall})
    report = {"runs": [{k: v for k, v in r.items() if k != "logits"} for r in runs], "comparisons": {}}
    if runs:
        x = runs[0]["logits"]
        for r in runs[1:]:
            y = r["logits"]
            if y.size != x.size:
                continue
            xm, ym = x.max(), y.max()
            lx = np.log(np.exp(x - xm).sum()) + xm
            ly = np.log(np.exp(y - ym).sum()) + ym
            px, py = np.exp(x - lx), np.exp(y - ly)
            kl = float(np.sum(px * (np.log(px + 1e-300) - np.log(py + 1e-300))))
            d = np.abs(x - y)
            tx = np.argsort(-x)[:10]
            ty = np.argsort(-y)[:10]
            c = {
                "top1": int(tx[0] == ty[0]), "top5_overlap": len(set(tx[:5].tolist()) & set(ty[:5].tolist())) / 5.0,
                "top10_overlap": len(set(tx.tolist()) & set(ty.tolist())) / 10.0,
                "kl": kl, "mean_abs": float(d.mean()), "max_abs": float(d.max()),
            }
            key = f"{r['tag']}_vs_{runs[0]['tag']}"
            report["comparisons"][key] = c
            print(json.dumps({key: c}, indent=2), flush=True)
    (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
