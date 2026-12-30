#!/usr/bin/env python3
"""Phase 11 alternating end-to-end benchmark for native MTP/EAGLE-3.

Each occurrence is a fresh CLI process (weights loaded, not cached between runs).
Config spec: TAG:VARIANT:PARITY where VARIANT is off|d1|d2|d3|d4|d5|adapt and
PARITY is 0|1.  Alternates config order every pair and saves raw stdout/stderr,
the exact command/environment and parsed timing/acceptance fields as JSON.
"""
from __future__ import annotations
import argparse, hashlib, json, os, pathlib, re, subprocess, sys, time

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


def run_one(tag, variant, parity, args, out_dir, pair, order):
    run_dir = out_dir / f"pair{pair}_order{order}_{tag}"
    run_dir.mkdir(parents=True, exist_ok=True)
    env = {k: v for k, v in os.environ.items() if not k.startswith("STRATA_NC_")}
    env.update({
        "LD_LIBRARY_PATH": "/opt/rocm/core-10.2/lib:/opt/rocm/lib",
        "HIP_VISIBLE_DEVICES": "0,1",
        "STRATA_NC_TP_SPILL": "40",
        "STRATA_NC_TP_SPILL_STAGE": "10",
        "STRATA_NC_SPILL_DECODE_RING": "1",
    })
    if parity:
        env["STRATA_NC_T1_CONSISTENT"] = "1"
    cmd = [BIN, "--model", MODEL, "--gpus", "2", "--tp", "2", "--ctx", "8192",
           "--chunk", "192", "--kv", "bf16", "--profile", args.profile,
           "--expert-profile", EPROF, "--reasoning", "none", "--temp", "0",
           "--seed", str(args.seed), "--cuda-graph", "0", "--cpu-threads", "32"]
    if args.workload == "raw":
        cmd += ["--ids", "1,21424", "--gen", str(args.gen)]
    elif args.workload == "multi":
        cmd += ["--chat-turns-file", DIAG + "/workloads/multi.tsv", "--gen", str(args.gen)]
    else:
        cmd += ["--chat", pathlib.Path(DIAG + f"/workloads/{args.workload}.txt").read_text(encoding="utf-8").strip(), "--gen", str(args.gen)]
    if variant != "off":
        env["STRATA_NC_EAGLE3"] = "1"
        cmd += ["--mtp", "1", "--mtp-gguf", MTPS]
        if variant == "adapt":
            cmd += ["--mtp-depth", str(args.adapt_depth), "--mtp-adaptive", "1"]
        else:
            cmd += ["--mtp-depth", variant[1:], "--mtp-adaptive", "0"]
    else:
        cmd += ["--mtp", "0"]
    cmd += args.extra
    t0 = time.perf_counter()
    pr = subprocess.run(cmd, cwd=BUILD, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=args.timeout)
    wall = time.perf_counter() - t0
    (run_dir / "run.out").write_bytes(pr.stdout)
    (run_dir / "run.err").write_bytes(pr.stderr)
    (run_dir / "command.json").write_text(json.dumps({"cmd": cmd, "env": env}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    out = pr.stdout.decode("utf-8", "replace")
    err = pr.stderr.decode("utf-8", "replace")
    pp = PP_RE.search(err)
    mtp = MTP_RE.search(err)
    load = LOAD_RE.search(err)
    rec = {
        "tag": tag, "variant": variant, "parity": parity, "pair": pair, "order": order,
        "workload": args.workload, "gen": args.gen, "rc": pr.returncode, "wall_s": round(wall, 3),
        "load_s": float(load.group(3)) if load else None,
        "prompt_tokens": int(pp.group(1)) if pp else None,
        "prefill_s": float(pp.group(2)) if pp else None,
        "prefill_tps": float(pp.group(3)) if pp else None,
        "tg_tokens": int(pp.group(4)) if pp else None,
        "tg_s": float(pp.group(5)) if pp else None,
        "decode_tps": float(pp.group(6)) if pp else None,
        "mtp_accepted": int(mtp.group(1)) if mtp else 0,
        "mtp_drafted": int(mtp.group(2)) if mtp else 0,
        "mtp_accept_pct": float(mtp.group(3)) if mtp else None,
        "mtp_tokens_per_round": float(mtp.group(4)) if mtp else None,
        "output_bytes": len(pr.stdout),
        "output_sha256": hashlib.sha256(pr.stdout).hexdigest(),
        "timing": parse_timing(err),
    }
    (run_dir / "result.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: rec[k] for k in ("pair", "order", "tag", "rc", "decode_tps", "tg_s", "mtp_accept_pct", "mtp_tokens_per_round", "output_sha256")}), flush=True)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--workload", default="english")
    ap.add_argument("--gen", type=int, default=128)
    ap.add_argument("--profile", default="C")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--pairs", type=int, default=3)
    ap.add_argument("--adapt-depth", type=int, default=3)
    ap.add_argument("--timeout", type=int, default=300)
    ap.add_argument("--config", action="append", required=True)
    ap.add_argument("--extra", action="append", default=[])
    a = ap.parse_args()
    cfgs = []
    for s in a.config:
        tag, variant, parity = s.split(":")
        cfgs.append((tag, variant, int(parity)))
    out_dir = pathlib.Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for pair in range(1, a.pairs + 1):
        order_cfgs = cfgs if pair % 2 == 1 else list(reversed(cfgs))
        for order, (tag, variant, parity) in enumerate(order_cfgs):
            records.append(run_one(tag, variant, parity, a, out_dir, pair, order))
    (out_dir / "results.json").write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
