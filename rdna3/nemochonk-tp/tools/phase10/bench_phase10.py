#!/usr/bin/env python3
"""Phase 10 alternating benchmark for Hamburg strict chat and raw decode.

Configs are supplied as TAG:PROFILE:KV:BINARY (profile A or C; kv bf16/q8_0).
Runs alternate order each pair, record binary SHA-256, effective env, timing
fields and strict final answer. Headline numbers are unprofiled.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import re
import subprocess
import sys
import time

ROOT = "/home/decode/AI/strata-rdna3"
BUILD_REL = "build-nemochonk-phase-compact"
MODEL = "/home/decode/AI/models/NemoChonk-Nano-95B-A7B-Preview-Uncensored-GGUF/MXFP4_MOE"
PHASE7 = pathlib.Path(ROOT) / "src-nemochonk/rdna3/nemochonk-tp/tools/phase7"
sys.path.insert(0, str(PHASE7))
import bench_phase7 as p7  # noqa: E402

TIMING_RE = re.compile(r"\[nc\]\[timing\]\s+(.*)")
STEP_RE = re.compile(r"\[nc\]\[step\]\s+idx=(\d+)\s+ms=([\d.]+)\s+phase=(\d+)\s+phase_ms=([\d.]+)")


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def parse_timing(text: str) -> dict:
    out = {}
    for line in text.splitlines():
        m = TIMING_RE.search(line)
        if not m:
            continue
        for tok in m.group(1).split():
            if "=" in tok:
                k, v = tok.split("=", 1)
                try:
                    out[k] = float(v) if any(c in v for c in ".eE") else int(v)
                except ValueError:
                    out[k] = v
    return out


def run_one(tag: str, cfg: dict, variant: str, prompt: str, out_dir: pathlib.Path,
            args, gen: int, pair: int) -> dict:
    run_dir = out_dir / f"pair{pair}_{variant}"
    run_dir.mkdir(parents=True, exist_ok=True)
    env = {k: v for k, v in os.environ.items() if not k.startswith("STRATA_NC_")}
    if args.mode == "hamburg":
        env.update(p7.BASE_ENV)
        env.update({
            "STRATA_NC_TP_SPILL": str(args.spill),
            "STRATA_NC_TP_SPILL_STAGE": str(args.stage),
            "STRATA_NC_SPILL_DECODE_RING": "1",
            "STRATA_NC_TP_PHASE_RESIDENT": "1",
            "STRATA_NC_TP_PHASE_POLICY": "krater",
            "STRATA_NC_TP_FAST_RELOAD": "1",
            "STRATA_NC_GPU_PLAN": "1",
        })
        cmd = [cfg["bin"], "--model", MODEL, "--chat", prompt, "--gen", str(gen),
               "--gpus", "2", "--tp", "2", "--ctx", str(args.ctx), "--chunk", str(args.chunk),
               "--mtp", "0", "--cuda-graph", "0", "--cpu-threads", "32",
               "--reasoning", args.reasoning, "--temp", str(args.temp),
               "--top-p", str(args.top_p), "--seed", str(args.seed), "--kv", cfg["kv"],
               "--expert-profile", os.path.join(ROOT, p7.PROFILE_REL),
               "--profile", cfg["profile"]]
    else:
        env.update({
            "LD_LIBRARY_PATH": "/opt/rocm/core-10.2/lib:/opt/rocm/lib",
            "HIP_VISIBLE_DEVICES": "0,1", "GPU_MAX_HW_QUEUES": "8",
            "STRATA_NO_ARENA_THP": "1", "STRATA_NC_ENABLE_SPILL_STATS": "0",
            "STRATA_NC_Q4_WMMA_DECODE": "0", "STRATA_NC_TP_SPILL": "0",
            "STRATA_NC_TP_SPILL_STAGE": str(args.stage),
            "STRATA_NC_TP_PHASE_RESIDENT": "0", "STRATA_NC_GPU_PLAN": "1",
        })
        cmd = [cfg["bin"], "--model", MODEL, "--ids", "1,21424", "--gen", str(gen),
               "--gpus", "2", "--tp", "2", "--ctx", "8192", "--chunk", "192",
               "--mtp", "0", "--cuda-graph", "0", "--cpu-threads", "32",
               "--reasoning", "low", "--temp", "0", "--top-p", "1.0",
               "--seed", str(args.seed), "--kv", cfg["kv"], "--profile", cfg["profile"]]
    for item in list(args.env) + cfg.get("env", []):
        k, v = item.split("=", 1)
        env[k] = v
    t0 = time.perf_counter()
    timed_out = False
    try:
        pr = subprocess.run(cmd, cwd=str(pathlib.Path(cfg["bin"]).resolve().parent), env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=args.timeout)
        rc, out, err = pr.returncode, pr.stdout, pr.stderr
    except subprocess.TimeoutExpired as e:
        rc, out, err, timed_out = 124, e.stdout or b"", e.stderr or b"", True
    wall = time.perf_counter() - t0
    (run_dir / "run.out").write_bytes(out)
    (run_dir / "run.err").write_bytes(err)
    (run_dir / "command.json").write_text(json.dumps({
        "cmd": cmd, "env": env, "cwd": str(pathlib.Path(cfg["bin"]).resolve().parent),
    }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    stdout = out.decode("utf-8", "replace")
    stderr = err.decode("utf-8", "replace")
    m = p7.PP_RE.search(stderr)
    ml = p7.LOAD_RE.search(stderr)
    mp = p7.PHASE_RE.search(stderr)
    strict = p7.parse_output(stdout, stderr, p7.EXPECTED_ANSWER, prompt,
                             "What is the storage code of Hamburg? Answer with the number only.",
                             gen, rc, timed_out) if args.mode == "hamburg" else {
        "gen_tokens": gen if rc == 0 else 0}
    timing = parse_timing(stderr)
    rec = {
        "variant": variant, "tag": cfg["tag"], "profile": cfg["profile"], "kv": cfg["kv"],
        "binary": cfg["bin"], "binary_sha256": sha256(cfg["bin"]), "pair": pair,
        "mode": args.mode, "gen_arg": gen, "rc": rc, "timed_out": timed_out,
        "wall_s": round(wall, 3), "load_s": float(ml.group(1)) if ml else None,
        "actual_chunk": int(ml.group(2)) if ml else None,
        "prompt_tokens": int(m.group(1)) if m else None,
        "internal_prefill_s": float(m.group(2)) if m else None,
        "prefill_tps": float(m.group(3)) if m else None,
        "cli_tg_tokens": int(m.group(4)) if m else None,
        "cli_tg_s": float(m.group(5)) if m else None,
        "cli_decode_tps": float(m.group(6)) if m else None,
        "phase_transition_ms": float(mp.group(1)) if mp else None,
        "timing": timing,
        "effective_env": {k: v for k, v in sorted(env.items()) if k.startswith("STRATA_NC_")},
        "output_sha256": hashlib.sha256(stdout.encode()).hexdigest(),
        **{k: v for k, v in strict.items() if k != "gen_tokens"},
    }
    print(json.dumps({k: rec[k] for k in (
        "variant", "tag", "pair", "rc", "prefill_tps", "phase_transition_ms",
        "cli_decode_tps", "output_sha256", "strict_final_exact_match") if k in rec},
        ensure_ascii=False), flush=True)
    return rec


def summarize(records: list[dict], variant: str, metric: str) -> dict:
    vals = sorted(r[metric] for r in records
                  if r["variant"] == variant and isinstance(r.get(metric), (int, float)))
    if not vals:
        return {"runs": 0, "median": None, "min": None, "max": None, "values": []}
    n = len(vals)
    median = vals[n // 2] if n % 2 else (vals[n // 2 - 1] + vals[n // 2]) / 2.0
    return {"runs": n, "median": median, "min": vals[0], "max": vals[-1], "values": vals}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("hamburg", "raw"), default="hamburg")
    ap.add_argument("--config", action="append", required=True,
                    metavar="TAG:PROFILE:KV:BINARY",
                    help="repeatable; optional fifth :ENV=VALUE,ENV=VALUE")
    ap.add_argument("--pairs", type=int, default=3)
    ap.add_argument("--gen", type=int, nargs="+", default=None)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--ctx", type=int, default=32768)
    ap.add_argument("--chunk", type=int, default=8192)
    ap.add_argument("--spill", type=int, default=46)
    ap.add_argument("--stage", type=int, default=16)
    ap.add_argument("--reasoning", default="high")
    ap.add_argument("--temp", type=float, default=0.0)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--timeout", type=int, default=420)
    ap.add_argument("--env", action="append", default=[])
    a = ap.parse_args()
    configs = []
    for spec in a.config:
        parts = spec.split(":", 4)
        if len(parts) < 4:
            ap.error(f"bad --config {spec!r}, expected TAG:PROFILE:KV:BINARY[:ENV=V,...]")
        tag, profile, kv, binary = parts[:4]
        if profile not in ("A", "C"):
            ap.error(f"profile must be A or C: {profile}")
        if kv not in ("bf16", "q8_0", "q4_0"):
            ap.error(f"bad kv: {kv}")
        env = [x for x in parts[4].split(",") if x] if len(parts) > 4 else []
        for item in env:
            if "=" not in item:
                ap.error(f"bad env in config: {item}")
        configs.append({"tag": tag, "profile": profile, "kv": kv,
                        "bin": str(pathlib.Path(binary).resolve()), "env": env})
    out_dir = pathlib.Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    prompt = (pathlib.Path(ROOT) / p7.FIXTURE_REL).read_text(encoding="utf-8")
    gens = a.gen or ([256] if a.mode == "hamburg" else [64, 256, 1024])
    records = []
    meta = {"mode": a.mode, "config": vars(a), "configs": configs,
            "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
            "gen_list": gens}
    for gen in gens:
        for p in range(1, a.pairs + 1):
            order = configs if p % 2 == 1 else list(reversed(configs))
            for cfg in order:
                variant = f"{cfg['tag']}__{cfg['profile']}__{cfg['kv']}"
                rec = run_one(cfg["tag"], cfg, variant, prompt, out_dir, a, gen, p)
                rec["gen_list_index"] = gen
                records.append(rec)
    variants = sorted({r["variant"] for r in records})
    summary = {"meta": meta, "records": records, "variants": {}}
    for gen in gens:
        for v in variants:
            sub = [r for r in records if r["variant"] == v and r["gen_arg"] == gen]
            metrics = ["prefill_tps", "internal_prefill_s", "phase_transition_ms",
                       "cli_decode_tps", "wall_s"]
            if a.mode == "hamburg":
                metrics += ["strict_final_exact_match", "reasoning_completed"]
            summary["variants"][f"{v}__gen{gen}"] = {
                m: summarize(sub, v, m) if m not in ("strict_final_exact_match", "reasoning_completed")
                else {"count": sum(bool(r.get(m)) for r in sub), "runs": len(sub)}
                for m in metrics
            }
            summary["variants"][f"{v}__gen{gen}"]["steady_tps"] = summarize(
                [dict(r, steady_tps=r.get("timing", {}).get("steady_tps")) for r in sub],
                v, "steady_tps")
            summary["variants"][f"{v}__gen{gen}"]["itl_p50_ms"] = summarize(
                [dict(r, itl_p50=r.get("timing", {}).get("itl_p50_ms")) for r in sub],
                v, "itl_p50")
            summary["variants"][f"{v}__gen{gen}"]["itl_p95_ms"] = summarize(
                [dict(r, itl_p95=r.get("timing", {}).get("itl_p95_ms")) for r in sub],
                v, "itl_p95")
            summary["variants"][f"{v}__gen{gen}"]["itl_p99_ms"] = summarize(
                [dict(r, itl_p99=r.get("timing", {}).get("itl_p99_ms")) for r in sub],
                v, "itl_p99")
    summary["all_rc0"] = all(r["rc"] == 0 for r in records)
    summary["all_strict"] = all(bool(r.get("strict_final_exact_match"))
                                for r in records if a.mode == "hamburg") if a.mode == "hamburg" else None
    (out_dir / "results.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
                                           encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "records"}, indent=2, ensure_ascii=False))
    return 0 if summary["all_rc0"] and (summary["all_strict"] is not False) else 1


if __name__ == "__main__":
    raise SystemExit(main())
