#!/usr/bin/env python3
"""Phase 9 alternating A/B/C full-model benchmark on the frozen Hamburg prompt.

All three configurations use the same Phase 8 binary:
  A: scalar attention, row-major W2 (exact default)
  B: WMMA attention, row-major W2
  C: WMMA attention, column-major W2 (experimental fastest)

Strict final-answer metrics are reused from the Phase 7 benchmark parser.
The order alternates every round to cancel thermal/clock drift.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "phase7"))
import bench_phase7 as p7  # noqa: E402

ROOT = p7.ROOT
BUILD_REL = p7.BUILD_REL
MODEL = p7.MODEL
FIXTURE_REL = p7.FIXTURE_REL
PROFILE_REL = p7.PROFILE_REL
EXPECTED_ANSWER = p7.EXPECTED_ANSWER


def sha256(path: str) -> str:
    return p7.sha256(path)


def run_variant(tag: str, binary: str, env_extra: dict, prompt: str, out_dir: Path, args) -> dict:
    run_dir = out_dir / tag
    run_dir.mkdir(parents=True, exist_ok=True)
    env = {k: v for k, v in os.environ.items() if not k.startswith("STRATA_NC_")}
    env.update(p7.BASE_ENV)
    env["STRATA_NC_TP_SPILL"] = str(args.spill)
    env["STRATA_NC_TP_SPILL_STAGE"] = str(args.stage)
    env.update(env_extra)
    env.setdefault("STRATA_NC_ATTN_WMMA", "0")
    question = "What is the storage code of Hamburg? Answer with the number only."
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
    (run_dir / "command.json").write_text(json.dumps({
        "cmd": cmd, "env": env, "cwd": str(Path(binary).parent),
    }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    stdout = out.decode("utf-8", "replace")
    stderr = err.decode("utf-8", "replace")
    m = p7.PP_RE.search(stderr)
    ml = p7.LOAD_RE.search(stderr)
    mp = p7.PHASE_RE.search(stderr)
    strict = p7.parse_output(stdout, stderr, EXPECTED_ANSWER, prompt, question,
                             args.gen, rc, timed_out)
    rec = {
        "tag": tag, "binary": binary, "binary_sha256": sha256(binary),
        "variant_env": env_extra,
        "effective_env": {k: env[k] for k in sorted(env) if k.startswith("STRATA_NC_")},
        "rc": rc, "timed_out": timed_out,
        "wall_s": round(wall, 3), "load_s": float(ml.group(1)) if ml else None,
        "actual_chunk": int(ml.group(2)) if ml else None,
        "prompt_tokens": int(m.group(1)) if m else None,
        "prefill_s": float(m.group(2)) if m else None,
        "prefill_tps": float(m.group(3)) if m else None,
        "gen_tokens": strict["gen_tokens"],
        "decode_tps": float(m.group(6)) if m else None,
        "phase_transition_ms": float(mp.group(1)) if mp else None,
        **{k: v for k, v in strict.items() if k != "gen_tokens"},
        "output_bytes": len(stdout),
        "output_sha256": hashlib.sha256(stdout.encode()).hexdigest(),
    }
    print(json.dumps(rec, ensure_ascii=False), flush=True)
    return rec


def summarize(records: list[dict], variant: str) -> dict:
    sel = [r for r in records if r["variant"] == variant]
    def stats(key: str) -> dict:
        vals = sorted(r[key] for r in sel if r.get(key) is not None)
        if not vals:
            return {"runs": len(sel), "median": None, "min": None, "max": None}
        return {
            "runs": len(vals),
            "median": vals[len(vals) // 2],
            "min": vals[0],
            "max": vals[-1],
            "values": vals,
        }
    return {
        "prefill_tps": stats("prefill_tps"),
        "prefill_s": stats("prefill_s"),
        "phase_transition_ms": stats("phase_transition_ms"),
        "decode_tps": stats("decode_tps"),
        "wall_s": stats("wall_s"),
        "strict_exact_count": sum(bool(r.get("strict_final_exact_match")) for r in sel),
        "completed_final_count": sum(bool(r.get("completed_final_answer")) for r in sel),
        "answer_anywhere_count": sum(bool(r.get("answer_present_anywhere")) for r in sel),
        "reasoning_completed_count": sum(bool(r.get("reasoning_completed")) for r in sel),
        "truncated_count": sum(bool(r.get("output_truncated_by_generation_limit")) for r in sel),
        "timeout_count": sum(bool(r.get("timed_out")) for r in sel),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default=os.path.join(ROOT, BUILD_REL, "results-opt/phase9/reference/ref-phase8-38515dc2"))
    ap.add_argument("--out-dir", default=os.path.join(ROOT, BUILD_REL, "results-opt/phase9/bench_baseline"))
    ap.add_argument("--pairs", type=int, default=3)
    ap.add_argument("--gen", type=int, default=256)
    ap.add_argument("--ctx", type=int, default=32768)
    ap.add_argument("--chunk", type=int, default=8192)
    ap.add_argument("--spill", type=int, default=46)
    ap.add_argument("--stage", type=int, default=16)
    ap.add_argument("--reasoning", default="high")
    ap.add_argument("--temp", type=float, default=0.0)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--timeout", type=int, default=420)
    ap.add_argument("--variants", default="ABC",
                    help="variant letters to alternate: A=scalar,row; B=WMMA,row; C=WMMA,W2col; F=C+hi-only attention+FP16 W1")
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    prompt = (Path(ROOT) / FIXTURE_REL).read_text(encoding="utf-8")
    variants = {
        "A": {"STRATA_NC_ATTN_WMMA": "0"},
        "B": {"STRATA_NC_ATTN_WMMA": "1"},
        "C": {"STRATA_NC_ATTN_WMMA": "1", "STRATA_NC_W2_COL": "1"},
        "F": {"STRATA_NC_ATTN_WMMA": "1", "STRATA_NC_W2_COL": "1",
              "STRATA_NC_ATTN_HILO": "0", "STRATA_NC_PREFILL_KERNEL": "fp16_tile128"},
    }
    names = tuple(ch for ch in args.variants.upper())
    bad = [ch for ch in names if ch not in variants]
    if bad:
        ap.error(f"unknown variants: {bad}")
    records = []
    meta = {
        "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
        "expected_answer": EXPECTED_ANSWER,
        "binary_sha256": sha256(args.bin),
        "config": vars(args),
        "base_env": p7.BASE_ENV,
        "variants": {k: variants[k] for k in names},
    }
    for p in range(1, args.pairs + 1):
        order = list(names) if (p % 2 == 1) else list(reversed(names))
        for name in order:
            rec = run_variant(f"pair{p}_{name}", args.bin, variants[name], prompt, out_dir, args)
            rec["pair"] = p
            rec["variant"] = name
            records.append(rec)
    summary = {
        "meta": meta,
        "records": records,
        "variants": {name: summarize(records, name) for name in names},
    }
    summary["all_rc0"] = all(r["rc"] == 0 for r in records)
    summary["all_strict_exact"] = all(bool(r.get("strict_final_exact_match")) for r in records)
    summary["all_reasoning_completed"] = all(bool(r.get("reasoning_completed")) for r in records)
    summary["any_truncated"] = any(bool(r.get("output_truncated_by_generation_limit")) for r in records)
    summary["any_timeout"] = any(bool(r.get("timed_out")) for r in records)
    (out_dir / "results.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "records"}, indent=2, ensure_ascii=False), flush=True)
    return 0 if summary["all_rc0"] and summary["all_strict_exact"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
