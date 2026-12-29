#!/usr/bin/env python3
"""Phase 11.3 interleaved end-to-end CLI benchmark.

Each occurrence is a fresh process (full model load). Configs alternate order
every pair. Every STRATA_NC_* switch is cleared unless explicitly requested by
the config's ENV spec, so oracle/trace switches never leak into headline runs.

Config spec: TAG:VARIANT:PARITY[:ENV_SPEC]
  VARIANT: off|d1|d2|d3|d4|d5|adapt
  PARITY:  0|1  (only 1 adds STRATA_NC_T1_CONSISTENT=1 as a diagnostic)
  ENV_SPEC: optional comma-separated KEY=VALUE env overrides, e.g.
            'STRATA_NC_VERIFY_DIRECT=1'
Workloads: english, json, russian, multi, raw64, or a path to a prompt file.
"""
from __future__ import annotations
import argparse, hashlib, json, os, pathlib, re, shlex, subprocess, sys, time

ROOT = "/home/decode/AI/strata-rdna3"
BUILD = ROOT + "/build-nemochonk-phase-compact"
BIN = BUILD + "/strata-nemochonk-pr"
MODEL = "/home/decode/AI/models/NemoChonk-Nano-95B-A7B-Preview-Uncensored-GGUF/MXFP4_MOE"
MTPS = "/home/decode/AI/models/NemoChonk-MTP-EAGLE3-v10.gguf"
EPROF = ROOT + "/src-nemochonk/rdna3/nemochonk-tp/tools/nemochonk.eprof.mixed"
DIAG = BUILD + "/results-opt/phase11/diagnostic"
PP_RE = re.compile(r"\[nc\] pp: (\d+) tok in ([\d.]+)s \(([\d.]+) tok/s\) \| tg: (\d+) tok in ([\d.]+)s \(([\d.]+) tok/s\)")
MTP_RE = re.compile(r"\[nc\] MTP: accepted=(\d+)/(\d+) \(([\d.]+)%, ([\d.]+) tok/step\)")
LOAD_RE = re.compile(r"\[nc\] Loaded TP=(\d+)\+EP=(\d+) in ([\d.]+)s")
RSS_RE = re.compile(r"Maximum resident set size \(kbytes\): (\d+)")
WALL_RE = re.compile(r"Elapsed \(wall clock\) time \(h:mm:ss or m:ss\): ([\d:.]+)")
LAYOUT_RE = re.compile(r"\[nc\]\s+Rank (\d+) GPU (\d+) .*dense=([\d.]+) GiB, kv\+scratch=([\d.]+) GiB, EP=(\[[^\]]+\]) ([\d.]+) GiB")


def parse_timing(err):
    out = {}
    for line in err.splitlines():
        if "[nc][timing]" in line:
            for tok in line.split():
                if "=" in tok:
                    k, v = tok.split("=", 1)
                    try:
                        out[k] = float(v) if any(c in v for c in ".eE") else int(v)
                    except ValueError:
                        out[k] = v
    return out


def parse_rounds(err):
    rounds = []
    for line in err.splitlines():
        if "[nc-tp][mtp-time]" in line:
            rec = {}
            for tok in line.split():
                if "=" in tok:
                    k, v = tok.split("=", 1)
                    try:
                        rec[k] = float(v) if any(c in v for c in ".eE") else int(v)
                    except ValueError:
                        rec[k] = v
            rounds.append(rec)
    return rounds


def run_one(tag, variant, parity, env_spec, args, out_dir, pair, order):
    run_dir = out_dir / f"pair{pair}_order{order}_{tag}"
    run_dir.mkdir(parents=True, exist_ok=True)
    env = {k: v for k, v in os.environ.items() if not k.startswith("STRATA_NC_")}
    env.update({
        "LD_LIBRARY_PATH": "/opt/rocm/core-10.2/lib:/opt/rocm/lib",
        "HIP_VISIBLE_DEVICES": "0,1",
        "STRATA_NC_TP_SPILL": str(args.spill),
        "STRATA_NC_TP_SPILL_STAGE": str(args.stage),
        "STRATA_NC_SPILL_DECODE_RING": str(args.ring),
    })
    if parity:
        env["STRATA_NC_T1_CONSISTENT"] = "1"
    for item in env_spec.split(","):
        if not item:
            continue
        if "=" not in item:
            raise SystemExit(f"bad ENV_SPEC item: {item}")
        k, v = item.split("=", 1)
        env[k] = v
    cmd = [BIN, "--model", MODEL, "--gpus", "2", "--tp", "2", "--ctx", str(args.ctx),
           "--chunk", str(args.chunk), "--kv", "bf16", "--profile", args.profile,
           "--expert-profile", EPROF, "--reasoning", "none", "--temp", "0",
           "--seed", str(args.seed), "--cuda-graph", "0", "--cpu-threads", "32"]
    if args.workload == "raw64":
        cmd += ["--ids", "1,21424", "--gen", str(args.gen)]
    elif args.workload == "multi":
        cmd += ["--chat-turns-file", DIAG + "/workloads/multi.tsv", "--gen", str(args.gen)]
    elif pathlib.Path(args.workload).is_file():
        if args.prompt_format == "raw":
            cmd += ["--prompt-file", args.workload, "--gen", str(args.gen)]
        else:
            cmd += ["--chat", pathlib.Path(args.workload).read_text(encoding="utf-8"), "--gen", str(args.gen)]
    else:
        txt = pathlib.Path(DIAG + f"/workloads/{args.workload}.txt")
        cmd += ["--chat", txt.read_text(encoding="utf-8").strip(), "--gen", str(args.gen)]
    adapt = args.adapt_depth
    if variant != "off":
        env["STRATA_NC_EAGLE3"] = "1"
        cmd += ["--mtp", "1", "--mtp-gguf", MTPS]
        if variant == "adapt":
            # Optional adaptive depth via extra flag in args.extra_adapt
            cmd += ["--mtp-depth", str(adapt), "--mtp-adaptive", "1"]
        else:
            cmd += ["--mtp-depth", variant[1:], "--mtp-adaptive", "0"]
        if args.adaptive is not None:
            cmd += ["--mtp-adaptive", "1" if args.adaptive else "0"]
    else:
        cmd += ["--mtp", "0"]
    cmd += args.extra
    timed_cmd = ["/usr/bin/time", "-v"] + cmd
    t0 = time.perf_counter()
    pr = subprocess.run(timed_cmd, cwd=BUILD, env=env, stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE, timeout=args.timeout)
    wall = time.perf_counter() - t0
    (run_dir / "run.out").write_bytes(pr.stdout)
    (run_dir / "run.err").write_bytes(pr.stderr)
    (run_dir / "command.json").write_text(
        json.dumps({"cmd": cmd, "env": env, "spec": f"{tag}:{variant}:{parity}:{env_spec}"}, indent=2) + "\n",
        encoding="utf-8")
    out = pr.stdout.decode("utf-8", "replace")
    err = pr.stderr.decode("utf-8", "replace")
    pp = PP_RE.search(err)
    mtp = MTP_RE.search(err)
    load = LOAD_RE.search(err)
    rss = RSS_RE.search(err)
    layouts = [
        {"rank": int(m.group(1)), "gpu": int(m.group(2)), "dense_gib": float(m.group(3)),
         "kv_scratch_gib": float(m.group(4)), "ep_gib": float(m.group(6)), "range": m.group(5)}
        for m in LAYOUT_RE.finditer(err)
    ]
    rounds = parse_rounds(err)
    rec = {
        "tag": tag, "variant": variant, "parity": parity, "env_spec": env_spec,
        "pair": pair, "order": order, "workload": args.workload, "gen": args.gen,
        "profile": args.profile, "spill": args.spill, "stage": args.stage, "ring": args.ring,
        "ctx": args.ctx, "chunk": args.chunk, "seed": args.seed,
        "rc": pr.returncode, "wall_s": round(wall, 3),
        "load_s": float(load.group(3)) if load else None,
        "prompt_tokens": int(pp.group(1)) if pp else None,
        "prefill_s": float(pp.group(2)) if pp else None,
        "prefill_tps": float(pp.group(3)) if pp else None,
        "ttft_ms": (float(pp.group(2)) * 1000.0) if pp else None,
        "tg_tokens": int(pp.group(4)) if pp else None,
        "tg_s": float(pp.group(5)) if pp else None,
        "decode_tps": float(pp.group(6)) if pp else None,
        "mtp_accepted": int(mtp.group(1)) if mtp else 0,
        "mtp_drafted": int(mtp.group(2)) if mtp else 0,
        "mtp_accept_pct": float(mtp.group(3)) if mtp else None,
        "mtp_tokens_per_round": float(mtp.group(4)) if mtp else None,
        "rss_kib": int(rss.group(1)) if rss else None,
        "layouts": layouts,
        "output_bytes": len(pr.stdout),
        "output_sha256": hashlib.sha256(pr.stdout).hexdigest(),
        "timing": parse_timing(err),
        "rounds": rounds,
        "round_summary": {},
    }
    if rounds:
        for k in ("draft_ms", "target_submit_ms", "verify_wait_ms", "rollback_refresh_ms", "round_ms"):
            vals = sorted(float(r[k]) for r in rounds if k in r)
            if vals:
                rec["round_summary"][k] = {
                    "median": vals[len(vals) // 2],
                    "min": vals[0], "max": vals[-1], "n": len(vals),
                }
    (run_dir / "result.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    short = {k: rec[k] for k in ("pair", "order", "tag", "rc", "decode_tps", "tg_s",
                                 "mtp_accept_pct", "mtp_tokens_per_round", "output_sha256")}
    print(json.dumps(short), flush=True)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--workload", default="english")
    ap.add_argument("--prompt-format", choices=("chat", "raw"), default="chat")
    ap.add_argument("--gen", type=int, default=128)
    ap.add_argument("--profile", default="C")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--pairs", type=int, default=3)
    ap.add_argument("--adapt-depth", type=int, default=3)
    ap.add_argument("--adaptive", type=int, default=None)
    ap.add_argument("--spill", type=int, default=40)
    ap.add_argument("--stage", type=int, default=10)
    ap.add_argument("--ring", type=int, default=1)
    ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--chunk", type=int, default=192)
    ap.add_argument("--timeout", type=int, default=300)
    ap.add_argument("--config", action="append", required=True)
    ap.add_argument("--extra", action="append", default=[])
    a = ap.parse_args()
    cfgs = []
    for s in a.config:
        parts = s.split(":", 3)
        tag, variant, parity = parts[0], parts[1], int(parts[2])
        env_spec = parts[3] if len(parts) > 3 else ""
        cfgs.append((tag, variant, parity, env_spec))
    out_dir = pathlib.Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for pair in range(1, a.pairs + 1):
        order_cfgs = cfgs if pair % 2 == 1 else list(reversed(cfgs))
        for order, (tag, variant, parity, env_spec) in enumerate(order_cfgs):
            records.append(run_one(tag, variant, parity, env_spec, a, out_dir, pair, order))
    (out_dir / "results.json").write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
