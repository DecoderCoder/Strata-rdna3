#!/usr/bin/env python3
"""Phase 7 alternating A/B and attribution benchmark on the frozen Hamburg prompt."""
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
FIXTURE_REL = "src-nemochonk/rdna3/nemochonk-tp/tools/fixtures/krater/prompts/hamburg_prompt.txt"
PROFILE_REL = "src-nemochonk/rdna3/nemochonk-tp/tools/nemochonk.eprof.mixed"
BASE_ENV = {
    "LD_LIBRARY_PATH": "/opt/rocm/core-10.2/lib:/opt/rocm/lib",
    "HIP_VISIBLE_DEVICES": "0,1", "GPU_MAX_HW_QUEUES": "8", "STRATA_NO_ARENA_THP": "1",
    "STRATA_NC_DENSE_Q8": "1", "STRATA_NC_DENSE_Q4": "1", "STRATA_NC_PROGRESS": "0",
    "STRATA_NC_Q4_WMMA_DECODE": "0", "STRATA_NC_ENABLE_SPILL_STATS": "0",
    "STRATA_NC_TP_SPILL": "40", "STRATA_NC_TP_SPILL_STAGE": "12",
    "STRATA_NC_SPILL_DECODE_RING": "1", "STRATA_NC_TP_PHASE_RESIDENT": "1",
    "STRATA_NC_TP_PHASE_POLICY": "krater", "STRATA_NC_TP_FAST_RELOAD": "1",
    "STRATA_NC_GPU_PLAN": "1",
}
PP_RE = re.compile(r"\[nc\] pp: (\d+) tok in ([\d.]+)s \(([\d.]+) tok/s\) \| tg: (\d+) tok in ([\d.]+)s \(([\d.]+) tok/s\)")
PHASE_RE = re.compile(r"\[nc-tp\]\[phase\] prefill->decode resident: total_ms=([\d.]+)")
LOAD_RE = re.compile(r"\[nc\] Loaded TP=.*? in ([\d.]+)s.*?chunk=(\d+)")


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def run_once(tag: str, binary: str, extra_env: dict, prompt: str, out_dir: Path,
             args) -> dict:
    run_dir = out_dir / tag
    run_dir.mkdir(parents=True, exist_ok=True)
    env = {k: v for k, v in os.environ.items() if not k.startswith("STRATA_NC_")}
    env.update(BASE_ENV)
    env.update(extra_env)
    cmd = [binary, "--model", MODEL, "--chat", prompt, "--gen", str(args.gen),
           "--gpus", "2", "--tp", "2", "--ctx", str(args.ctx), "--chunk", str(args.chunk),
           "--mtp", "0", "--cuda-graph", "0", "--cpu-threads", "32",
           "--reasoning", args.reasoning, "--temp", str(args.temp),
           "--top-p", str(args.top_p), "--seed", str(args.seed), "--kv", "bf16",
           "--expert-profile", os.path.join(ROOT, PROFILE_REL)]
    t0 = time.perf_counter()
    timed_out = False
    try:
        p = subprocess.run(cmd, cwd=str(Path(binary).parent), env=env,
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                           timeout=args.timeout)
        rc, out, err = p.returncode, p.stdout, p.stderr
    except subprocess.TimeoutExpired as e:
        timed_out = True
        rc, out, err = 124, e.stdout or b"", e.stderr or b""
    wall = time.perf_counter() - t0
    (run_dir / "run.out").write_bytes(out)
    (run_dir / "run.err").write_bytes(err)
    stdout = out.decode("utf-8", "replace")
    stderr = err.decode("utf-8", "replace")
    m = PP_RE.search(stderr)
    ml = LOAD_RE.search(stderr)
    mp = PHASE_RE.search(stderr)
    rec = {
        "tag": tag, "binary": binary, "binary_sha256": sha256(binary),
        "extra_env": extra_env, "rc": rc, "timed_out": timed_out,
        "wall_s": round(wall, 3), "load_s": float(ml.group(1)) if ml else None,
        "actual_chunk": int(ml.group(2)) if ml else None,
        "prompt_tokens": int(m.group(1)) if m else None,
        "prefill_s": float(m.group(2)) if m else None,
        "prefill_tps": float(m.group(3)) if m else None,
        "gen_tokens": int(m.group(4)) if m else None,
        "decode_tps": float(m.group(6)) if m else None,
        "phase_transition_ms": float(mp.group(1)) if mp else None,
        "found": "34236" in stdout, "output_bytes": len(stdout),
        "output_sha256": hashlib.sha256(stdout.encode()).hexdigest(),
        "final": stdout.rsplit("[/THINK]", 1)[-1].strip()[:120],
    }
    print(json.dumps(rec, ensure_ascii=False), flush=True)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default=os.path.join(ROOT, BUILD_REL, "results-opt/phase7/ref-phase7-3ef7b6a5"))
    ap.add_argument("--cand", default=os.path.join(ROOT, BUILD_REL, "strata-nemochonk-pr"))
    ap.add_argument("--out-dir", default=os.path.join(ROOT, BUILD_REL, "results-opt/phase7/bench"))
    ap.add_argument("--pairs", type=int, default=3)
    ap.add_argument("--attribution", action="store_true")
    ap.add_argument("--gen", type=int, default=64)
    ap.add_argument("--ctx", type=int, default=32768)
    ap.add_argument("--chunk", type=int, default=4096)
    ap.add_argument("--reasoning", default="high")
    ap.add_argument("--temp", type=float, default=0.0)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--timeout", type=int, default=300)
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    prompt = (Path(ROOT) / FIXTURE_REL).read_text(encoding="utf-8")
    variants = {
        "reference": (args.ref, {}),
        "indexer_only": (args.cand, {"STRATA_NC_ATTN_WMMA": "0", "STRATA_NC_TOPK_KEEP_SORT": "1"}),
        "topk_only": (args.cand, {"STRATA_NC_ATTN_WMMA": "0", "STRATA_NC_IDX_REF": "1"}),
        "attention_only": (args.cand, {"STRATA_NC_ATTN_WMMA": "1", "STRATA_NC_IDX_REF": "1", "STRATA_NC_TOPK_KEEP_SORT": "1"}),
        "combined": (args.cand, {"STRATA_NC_ATTN_WMMA": "1"}),
    }
    records = []
    meta = {
        "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
        "ref_sha256": sha256(args.ref), "cand_sha256": sha256(args.cand),
        "config": vars(args), "base_env": BASE_ENV,
    }
    # Alternating A/B pairs: A B / B A / A B.
    for p in range(1, args.pairs + 1):
        order = ["reference", "combined"] if (p % 2 == 1) else ["combined", "reference"]
        for which in order:
            binary, env = variants[which]
            rec = run_once(f"pair{p}_{which}", binary, env, prompt, out_dir, args)
            rec["pair"] = p
            records.append(rec)
    if args.attribution:
        for which in ("indexer_only", "topk_only", "attention_only"):
            binary, env = variants[which]
            rec = run_once(f"attrib_{which}", binary, env, prompt, out_dir, args)
            rec["pair"] = None
            records.append(rec)
    # Summary of completed non-timeout reference-vs-combined pairs.
    ref = [r for r in records if r["tag"].startswith("pair") and r["tag"].endswith("reference") and r["rc"] == 0]
    comb = [r for r in records if r["tag"].startswith("pair") and r["tag"].endswith("combined") and r["rc"] == 0]
    summary = {
        "meta": meta, "records": records,
        "ref_median_pp_tps": sorted(r["prefill_tps"] for r in ref)[len(ref) // 2] if ref else None,
        "combined_median_pp_tps": sorted(r["prefill_tps"] for r in comb)[len(comb) // 2] if comb else None,
        "ref_median_wall_s": sorted(r["wall_s"] for r in ref)[len(ref) // 2] if ref else None,
        "combined_median_wall_s": sorted(r["wall_s"] for r in comb)[len(comb) // 2] if comb else None,
    }
    (out_dir / "results.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary["summary"] if "summary" in summary else {
        k: v for k, v in summary.items() if k != "records"
    }, indent=2, ensure_ascii=False), flush=True)
    return 0 if all(r["rc"] == 0 for r in records) else 1


if __name__ == "__main__":
    sys.exit(main())
