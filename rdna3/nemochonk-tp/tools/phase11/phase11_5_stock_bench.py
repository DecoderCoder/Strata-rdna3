#!/usr/bin/env python3
"""Phase 11.5 alternating end-to-end benchmark for the stock Basalt target.

Each occurrence is a fresh CLI process (weights loaded, not cached between runs).
Config spec: TAG:VARIANT:PARITY[:KEY=VALUE,KEY=VALUE].
Variants:
  off       unloaded --mtp 0
  loaded0   loaded drafter, --mtp-depth 0 (loaded-zero maintenance)
  d1..d5    fixed neural depth, --mtp-adaptive 0
  adapt     legacy acceptance-EMA adaptive (--mtp-depth adapt_depth)
  auto1..5  opt-in --mtp-policy auto without lookup, max depth cap
  lookup    standalone suffix lookup (--mtp 0 --lookup N)
  auto1s..5 opt-in auto + suffix lookup, max depth cap
Every STRATA_NC_* switch is cleared first; the config env can override defaults.
"""
from __future__ import annotations
import argparse, hashlib, json, os, pathlib, re, subprocess, sys, time

ROOT = "/home/decode/AI/strata-rdna3"
BUILD = ROOT + "/build-nemochonk-phase-compact"
BIN = BUILD + "/strata-nemochonk-pr"
MODEL = os.environ.get("STOCK_MODEL", ROOT + "/../models/Krater-Mistral-5-Nano-Basalt/Mistral-5-Nano-Preview-MXFP4.basalt")
MTPS = os.environ.get("STOCK_MTP", MODEL + ".mtp")
EPROF = ROOT + "/src-nemochonk/rdna3/nemochonk-tp/tools/nemochonk.eprof.mixed"
DIAG = BUILD + "/results-opt/phase11/diagnostic"
PP_RE = re.compile(r"\[nc\] pp: (\d+) tok in ([\d.]+)s \(([\d.]+) tok/s\) \| tg: (\d+) tok in ([\d.]+)s \(([\d.]+) tok/s\)")
MTP_RE = re.compile(r"\[nc\] MTP: accepted=(\d+)/(\d+) \(([\d.]+)%, ([\d.]+) tok/step\)")
LOAD_RE = re.compile(r"\[nc\] Loaded TP=(\d+)\+EP=(\d+) in ([\d.]+)s")
RSS_RE = re.compile(r"Maximum resident set size \(kbytes\): (\d+)")
LAYOUT_RE = re.compile(r"\[nc\]\s+Rank (\d+) GPU (\d+) \(.*?\): dense=([\d.]+) GiB, kv\+scratch=([\d.]+) GiB, EP=\[([^\]]+)\] ([\d.]+) GiB")
SUMMARY_RE = re.compile(r"\[nc-tp\]\[mtp-policy-summary\] (.*)")
TRACE_RE = re.compile(r"\[nc-tp\]\[mtp-policy-trace\] (.*)")


def parse_kv_line(line):
    out = {}
    for tok in line.split():
        if "=" in tok:
            k, v = tok.split("=", 1)
            try:
                out[k] = float(v) if any(c in v for c in ".eE") else int(v)
            except ValueError:
                out[k] = v
    return out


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


def parse_summary(err):
    m = SUMMARY_RE.search(err)
    if not m:
        return {}
    text = m.group(1)
    out = parse_kv_line(text)
    tm = re.search(r"time_ms\[([^\]]*)\]", text)
    if tm:
        out["time_ms_by_depth"] = parse_kv_line(tm.group(1))
    dm = re.search(r"drafted\[([^\]]*)\]", text)
    if dm:
        out["drafted_by_source"] = parse_kv_line(dm.group(1))
    am = re.search(r"accepted\[([^\]]*)\]", text)
    if am:
        out["accepted_by_source"] = parse_kv_line(am.group(1))
    return out


def parse_trace(err):
    rows = []
    for line in err.splitlines():
        m = TRACE_RE.search(line)
        if not m:
            continue
        row = parse_kv_line(m.group(1))
        rows.append(row)
    return rows


def apply_env_spec(env, spec):
    for item in spec.split(","):
        if not item:
            continue
        if "=" not in item:
            continue
        k, v = item.split("=", 1)
        if v == "__UNSET__":
            env.pop(k, None)
        else:
            env[k] = v


def build_command(variant, parity, args):
    cmd = [BIN, "--model", MODEL, "--gpus", "2", "--tp", "2", "--ctx", str(args.ctx),
           "--chunk", str(args.chunk), "--kv", args.kv, "--profile", args.profile,
           "--expert-profile", EPROF, "--reasoning", args.reasoning, "--temp", str(args.temp),
           "--top-p", str(args.top_p), "--min-p", str(args.min_p), "--top-k", str(args.top_k),
           "--seed", str(args.seed), "--cuda-graph", "0", "--cpu-threads", str(args.cpu_threads)]
    if args.workload == "raw":
        cmd += ["--ids", args.ids, "--gen", str(args.gen)]
    elif args.workload == "multi":
        cmd += ["--chat-turns-file", DIAG + "/workloads/multi.tsv", "--gen", str(args.gen)]
    elif args.prompt_file:
        # Match historical shell `PROMPT=$(cat FILE)`: remove trailing LF/newlines
        # only, preserving a trailing CR and all other prompt bytes/hash.
        # Read raw bytes then decode: Python text mode universal-newline would
        # translate CRLF -> LF and drop the historical trailing CR.
        prompt = pathlib.Path(args.prompt_file).read_bytes().decode("utf-8").rstrip("\n")
        if args.prompt_format == "raw":
            cmd += ["--prompt", prompt]
        else:
            cmd += ["--chat", prompt]
        cmd += ["--gen", str(args.gen)]
    else:
        # Same normalization as Phase 11.3 run_one.sh (`$(cat file)`), not
        # Python .strip(): the Russian fixture has a trailing CR that affects
        # the historical prompt bytes/hash and greedy trajectory.
        prompt = pathlib.Path(DIAG + f"/workloads/{args.workload}.txt").read_bytes().decode("utf-8").rstrip("\n")
        cmd += ["--chat", prompt, "--gen", str(args.gen)]

    if variant == "off":
        cmd += ["--mtp", "0"]
        return cmd
    if variant == "plain":
        # the pack's own plain MTP block (blk.40), no STRATA_NC_EAGLE3
        cmd += ["--mtp", "1", "--mtp-depth", "3", "--mtp-adaptive", "0", "--mtp-sample", "1"]
        return cmd
    if variant == "lookup":
        cmd += ["--mtp", "0", "--lookup", str(args.lookup_min), "--lookup-max-t", str(args.lookup_max_t)]
        return cmd
    if variant.startswith("d") and variant[1:].isdigit():
        depth = int(variant[1:])
        cmd += ["--mtp", "1", "--mtp-gguf", MTPS, "--mtp-depth", str(depth), "--mtp-adaptive", "0", "--mtp-sample", "1"]
        return cmd
    if variant == "adapt":
        cmd += ["--mtp", "1", "--mtp-gguf", MTPS, "--mtp-depth", str(args.adapt_depth), "--mtp-adaptive", "1", "--mtp-sample", "1"]
        return cmd
    if variant.startswith("auto"):
        m = re.match(r"auto(\d)(s?)$", variant)
        if not m:
            raise SystemExit(f"bad auto variant {variant}")
        depth = int(m.group(1)); suffix = bool(m.group(2))
        cmd += ["--mtp", "1", "--mtp-gguf", MTPS, "--mtp-depth", str(depth), "--mtp-adaptive", "0",
                "--mtp-policy", "auto", "--mtp-sample", "1"]
        if suffix:
            cmd += ["--lookup", str(args.lookup_min), "--lookup-max-t", str(args.lookup_max_t)]
        return cmd
    raise SystemExit(f"unknown variant {variant}")


def check_kernel_health(out_dir):
    pattern = "device lost from bus|ring .*timeout|GPU Recovery Failed|GPU reset|PCIe Bus Error|DPC: containment event"
    pr = subprocess.run(["journalctl", "-k", "-b", "--utc", "-o", "short-iso", "--no-pager", "-g", pattern],
                        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=30)
    txt = (pr.stdout or "").strip()
    bad = txt and "No entries" not in txt and len(txt.splitlines()) > 0
    if bad:
        (out_dir / "FAULT_STOP.txt").write_text(txt + "\n", encoding="utf-8")
        raise RuntimeError("kernel fault signature detected; stopping benchmark without GPU retry")


def run_one(tag, variant, parity, env_spec, args, out_dir, pair, order):
    check_kernel_health(out_dir)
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
    if variant in ("d2", "d3", "d4", "d5", "adapt") or variant.startswith("auto"):
        env["STRATA_NC_EAGLE3"] = "1"
    if variant in ("plain", "d2", "d3", "d4", "d5", "adapt") or variant.startswith("auto"):
        env["STRATA_NC_VERIFY_DIRECT"] = "1"
    if args.verify_direct is not None:
        env["STRATA_NC_VERIFY_DIRECT"] = "1" if args.verify_direct else "0"
    if args.cuda_graph is not None:
        env["STRATA_NC_CUDA_GRAPH"] = str(args.cuda_graph)
    apply_env_spec(env, env_spec)
    cmd = build_command(variant, parity, args)
    # No external /usr/bin/time -v wrapper: it echoes the full CLI command line
    # (including user prompt bytes) into normal stderr logs. VRAM is captured
    # from the engine's placement/cache lines; probe/watch memory separately.
    t0 = time.perf_counter()
    pr = subprocess.run(cmd, cwd=BUILD, env=env, stdout=subprocess.PIPE,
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
    trace = parse_trace(err) if args.parse_trace else []
    summary = parse_summary(err)
    rec = {
        "tag": tag, "variant": variant, "parity": parity, "env_spec": env_spec,
        "pair": pair, "order": order, "workload": args.workload, "gen": args.gen,
        "prompt_label": args.prompt_label, "profile": args.profile, "kv": args.kv,
        "spill": args.spill, "stage": args.stage, "ring": args.ring,
        "ctx": args.ctx, "chunk": args.chunk, "seed": args.seed, "temp": args.temp,
        "top_p": args.top_p, "reasoning": args.reasoning,
        "verify_direct": args.verify_direct, "rc": pr.returncode, "wall_s": round(wall, 3),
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
        "policy_summary": summary,
        "policy_trace": trace,
    }
    (run_dir / "result.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    if pr.returncode != 0:
        (out_dir / "FAULT_STOP.txt").write_text(
            f"nonzero rc={pr.returncode} in {run_dir}; see run.err\n", encoding="utf-8")
        raise RuntimeError(f"run failed rc={pr.returncode}: {run_dir}")
    check_kernel_health(out_dir)
    short = {k: rec[k] for k in ("pair", "order", "tag", "rc", "decode_tps", "tg_tokens", "tg_s",
                                 "mtp_accepted", "mtp_drafted", "mtp_accept_pct", "output_sha256")}
    if summary:
        short["policy_rounds"] = summary.get("rounds")
        short["emitted"] = summary.get("emitted")
    print(json.dumps(short), flush=True)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--workload", default="english")
    ap.add_argument("--prompt-file", default="")
    ap.add_argument("--prompt-label", default="")
    ap.add_argument("--prompt-format", choices=("chat", "raw"), default="chat")
    ap.add_argument("--ids", default="1,21424")
    ap.add_argument("--gen", type=int, default=128)
    ap.add_argument("--profile", default="C")
    ap.add_argument("--kv", default="bf16")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--temp", type=float, default=0.0)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--min-p", type=float, default=0.005)
    ap.add_argument("--top-k", type=int, default=0)
    ap.add_argument("--reasoning", default="none")
    ap.add_argument("--pairs", type=int, default=3)
    ap.add_argument("--adapt-depth", type=int, default=3)
    ap.add_argument("--lookup-min", type=int, default=3)
    ap.add_argument("--lookup-max-t", type=int, default=5)
    ap.add_argument("--spill", type=int, default=46)
    ap.add_argument("--stage", type=int, default=16)
    ap.add_argument("--ring", type=int, default=1)
    ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--chunk", type=int, default=192)
    ap.add_argument("--cpu-threads", type=int, default=32)
    ap.add_argument("--verify-direct", type=int, default=1,
                    help="1 default for spec controls; set 0 to omit direct verify dispatch")
    ap.add_argument("--cuda-graph", type=int, default=None)
    ap.add_argument("--parse-trace", action="store_true")
    ap.add_argument("--timeout", type=int, default=300)
    ap.add_argument("--config", action="append", required=True)
    a = ap.parse_args()
    if a.prompt_file and not a.prompt_label:
        a.prompt_label = pathlib.Path(a.prompt_file).stem
    if a.verify_direct == 0:
        a.verify_direct = None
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
