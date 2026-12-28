#!/usr/bin/env python3
"""Phase 6 controlled logit-capture diagnostics for failed retrieval configs.

Runs the frozen Phase 5 binary under selected spill/prefill configurations on
one synthetic long prompt, captures only positions after a fixed prefix, and
reports top-1 agreement / KL / logit error against the first config.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np

TOOLS = Path("/home/decode/AI/strata-rdna3/src-nemochonk/rdna3/nemochonk-tp/tools")
sys.path.insert(0, str(TOOLS))
import numerical_suite as ns

ROOT = Path("/home/decode/AI/strata-rdna3")
BUILD = ROOT / "build-nemochonk-phase-compact"
REF = BUILD / "results-opt/phase6/ref-phase5-4fdb3674"
PROFILE = TOOLS / "nemochonk.eprof.mixed"
MODEL = Path("/home/decode/AI/models/NemoChonk-Nano-95B-A7B-Preview-Uncensored-GGUF/MXFP4_MOE")

COMMON = {
    "HIP_VISIBLE_DEVICES": "0,1", "GPU_MAX_HW_QUEUES": "8", "STRATA_NO_ARENA_THP": "1",
    "STRATA_NC_DENSE_Q8": "1", "STRATA_NC_DENSE_Q4": "1", "STRATA_NC_PROGRESS": "0",
    "STRATA_NC_Q4_WMMA_DECODE": "0", "STRATA_NC_ENABLE_SPILL_STATS": "0",
    "STRATA_NC_DETERMINISTIC_VALIDATE": "0",
}

CONFIGS = {
    "c4096_s40": {
        "STRATA_NC_TP_SPILL": "40", "STRATA_NC_TP_SPILL_STAGE": "12",
        "STRATA_NC_TP_PHASE_RESIDENT": "1", "STRATA_NC_TP_PHASE_POLICY": "krater",
        "STRATA_NC_TP_FAST_RELOAD": "1", "STRATA_NC_SPILL_DECODE_RING": "1",
    },
    "c2048_s20": {
        "STRATA_NC_TP_SPILL": "20", "STRATA_NC_TP_SPILL_STAGE": "10",
        "STRATA_NC_TP_PHASE_RESIDENT": "1", "STRATA_NC_TP_PHASE_POLICY": "krater",
        "STRATA_NC_TP_FAST_RELOAD": "1", "STRATA_NC_SPILL_DECODE_RING": "1",
    },
    "c2048_s20_nophase": {
        "STRATA_NC_TP_SPILL": "20", "STRATA_NC_TP_SPILL_STAGE": "10",
        "STRATA_NC_TP_PHASE_RESIDENT": "0", "STRATA_NC_SPILL_DECODE_RING": "1",
    },
    "c4096_s40_sibling": {
        "STRATA_NC_TP_SPILL": "40", "STRATA_NC_TP_SPILL_STAGE": "12",
        "STRATA_NC_TP_PHASE_RESIDENT": "1", "STRATA_NC_TP_PHASE_POLICY": "krater",
        "STRATA_NC_TP_FAST_RELOAD": "1", "STRATA_NC_SPILL_DECODE_RING": "1",
    },
    "mode3": {
        "STRATA_NC_TP_SPILL": "40", "STRATA_NC_TP_SPILL_STAGE": "12",
        "STRATA_NC_TP_PHASE_RESIDENT": "0",
        "STRATA_NC_PREFILL_KERNEL": "fp16_tile128", "STRATA_NC_MOE_TILE128_MIN_COUNT": "0",
    },
    "mode4": {
        "STRATA_NC_TP_SPILL": "40", "STRATA_NC_TP_SPILL_STAGE": "12",
        "STRATA_NC_TP_PHASE_RESIDENT": "0",
        "STRATA_NC_PREFILL_KERNEL": "fp16_tile128_unrounded", "STRATA_NC_MOE_TILE128_MIN_COUNT": "0",
    },
    "cpu_plan": {
        "STRATA_NC_TP_SPILL": "40", "STRATA_NC_TP_SPILL_STAGE": "12",
        "STRATA_NC_TP_PHASE_RESIDENT": "1", "STRATA_NC_TP_PHASE_POLICY": "krater",
        "STRATA_NC_TP_FAST_RELOAD": "1", "STRATA_NC_SPILL_DECODE_RING": "1",
        "STRATA_NC_GPU_PLAN": "0",
    },
    "gpu_plan": {
        "STRATA_NC_TP_SPILL": "40", "STRATA_NC_TP_SPILL_STAGE": "12",
        "STRATA_NC_TP_PHASE_RESIDENT": "1", "STRATA_NC_TP_PHASE_POLICY": "krater",
        "STRATA_NC_TP_FAST_RELOAD": "1", "STRATA_NC_SPILL_DECODE_RING": "1",
        "STRATA_NC_GPU_PLAN": "1",
    },
}


def run_capture(tag: str, prompts, workdir: Path, chunk: int, env_extra: dict, binary: Path = REF):
    pfile = workdir / f"prompts_{tag}.txt"
    with pfile.open("w", encoding="utf-8") as f:
        f.write("# phase6 logit diagnostic\n")
        for label, text, prefix in prompts:
            f.write(f"@prefix {prefix}\n")
            f.write(text.replace("\n", " ") + "\n")
    cap = workdir / f"{tag}.logits"
    env = {k: v for k, v in os.environ.items() if not k.startswith("STRATA_NC_")}
    env.update(COMMON)
    env["LD_LIBRARY_PATH"] = ns.ROCM_LD
    env.update(env_extra)
    env["STRATA_NC_ENABLE_LOGIT_CAPTURE"] = "1"
    env["STRATA_NC_LOGIT_CAPTURE_PATH"] = str(cap)
    cmd = [
        str(binary), "--model", str(MODEL), "--gpus", "2", "--tp", "2",
        "--ctx", "32768", "--chunk", str(chunk), "--mtp", "0", "--cuda-graph", "0",
        "--cpu-threads", "32", "--kv", "bf16", "--reasoning", "low", "--temp", "0",
        "--expert-profile", str(PROFILE), "--teacher-force-file", str(pfile),
    ]
    out = workdir / f"{tag}.out"
    err = workdir / f"{tag}.err"
    import subprocess, time
    t0 = time.time()
    with out.open("wb") as fo, err.open("wb") as fe:
        proc = subprocess.run(cmd, cwd=str(BUILD), env=env, stdout=fo, stderr=fe, timeout=600)
    wall = time.time() - t0
    errtext = err.read_text(errors="replace")
    if proc.returncode != 0:
        raise RuntimeError(f"{tag}: rc={proc.returncode}\n{errtext[-2000:]}")
    recs = []
    for step, pos, cch, logits in ns.parse_capture_records(cap):
        recs.append((step, pos, cch, logits.astype(np.float64)))
    print(f"[{tag}] wall={wall:.1f}s records={len(recs)} file={cap.stat().st_size/1e6:.1f}MB", flush=True)
    # Keep only a bounded tail in memory; reports are tiny.
    return {"tag": tag, "wall": wall, "recs": recs, "stderr": errtext, "cap_bytes": cap.stat().st_size}


def compare(a, b):
    n = min(len(a["recs"]), len(b["recs"]))
    if n == 0:
        return {"positions": 0}
    top1 = top5 = top10 = 0
    kl_ab = []
    abs_mean = []
    max_abs = []
    for i in range(n):
        x = a["recs"][i][3]
        y = b["recs"][i][3]
        xm, ym = x.max(), y.max()
        lx = np.log(np.exp(x - xm).sum()) + xm
        ly = np.log(np.exp(y - ym).sum()) + ym
        px = np.exp(x - lx)
        py = np.exp(y - ly)
        kl_ab.append(float(np.sum(px * (np.log(px + 1e-300) - np.log(py + 1e-300)))))
        d = np.abs(x - y)
        abs_mean.append(float(d.mean()))
        max_abs.append(float(d.max()))
        tx = np.argpartition(-x, 10)[:10]
        ty = np.argpartition(-y, 10)[:10]
        top1 += int(tx[0] == ty[0])
        top5 += len(set(tx[:5].tolist()) & set(ty[:5].tolist()))
        top10 += len(set(tx.tolist()) & set(ty.tolist()))
    return {
        "positions": n,
        "top1": top1 / n, "top5_overlap": top5 / (5 * n), "top10_overlap": top10 / (10 * n),
        "kl_mean": float(np.mean(kl_ab)), "kl_max": float(np.max(kl_ab)),
        "mean_abs_logit_err": float(np.mean(abs_mean)),
        "max_abs_logit_err": float(np.max(max_abs)),
        "per_pos_kl": kl_ab,
        "per_pos_max_abs": max_abs,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=BUILD / "results-opt/phase6/logit_diag")
    ap.add_argument("--configs", default="c4096_s40,c2048_s20,c2048_s20_nophase")
    ap.add_argument("--chunk", type=int, default=4096)
    ap.add_argument("--prefix", type=int, default=2048)
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--bin", type=Path, default=REF)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    # About 2050 tokens: enough to exercise two 2048-token chunks / spill path,
    # while capturing only a handful of positions after the prefix.
    base = ns.prompt_set()[0][1]
    long_text = ("\n".join([base] * 9))
    prompts = [("long_diag", long_text, args.prefix)]
    names = [x.strip() for x in args.configs.split(",") if x.strip()]
    runs = []
    for name in names:
        tag = name
        env = dict(CONFIGS[name])
        # baseline keys use spill40 etc; teacher mode disables phases only when explicit
        env.setdefault("STRATA_NC_TP_PHASE_RESIDENT", "0")
        if name in ("c4096_s40", "c2048_s20", "c4096_s40_sibling", "cpu_plan", "gpu_plan"):
            chunk = 2048 if "2048" in name else 4096
        else:
            chunk = args.chunk
        r = run_capture(tag, prompts, args.out, chunk, env, args.bin)
        r["env"] = env
        r["chunk"] = chunk
        runs.append(r)
    report = {"runs": [{k: v for k, v in r.items() if k != "recs"} for r in runs], "comparisons": {}}
    ref = runs[0]
    for r in runs[1:]:
        report["comparisons"][f"{r['tag']}_vs_{ref['tag']}"] = compare(ref, r)
        print(json.dumps({f"{r['tag']}_vs_{ref['tag']}": {
            k: v for k, v in report["comparisons"][f"{r['tag']}_vs_{ref['tag']}"].items()
            if not k.startswith("per_pos")}}, indent=2), flush=True)
    (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    for r in runs:
        p = args.out / f"{r['tag']}.logits"
        if p.exists():
            p.unlink()


if __name__ == "__main__":
    main()
