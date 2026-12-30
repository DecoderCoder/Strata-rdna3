#!/usr/bin/env python3
"""Measure T=2..6 on a fixed sequence or run real EAGLE-3 requests with one load."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess

import phase11_6_experiment as p


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--binary", default=p.BIN)
    parser.add_argument("--mode", choices=("target_only", "full", "real", "off"), default="target_only")
    parser.add_argument("--repeats", type=int, default=4)
    parser.add_argument("--profile", choices=("A", "C"), default="C")
    parser.add_argument("--trajectory", type=Path, help="Space-separated prompt and continuation IDs for oracle modes")
    parser.add_argument("--compare", type=Path, help="Check real greedy output against a previous run directory")
    parser.add_argument("--holdout", action="store_true", help="Use separate short chat prompts instead of Phase 11.6")
    parser.add_argument("--variant", choices=("auto5", "d2", "d3"), default="auto5")
    parser.add_argument("--env", action="append", default=[])
    args = parser.parse_args()
    oracle = args.mode in ("target_only", "full")
    if args.repeats < 1:
        parser.error("Use positive repetitions")
    if oracle and (args.profile != "C" or args.variant != "auto5" or args.compare or args.holdout):
        parser.error("Use profile C auto5 for the mixed-depth oracle")
    expected = {}
    if args.compare:
        for line in (args.compare / "rows.jsonl").read_text().splitlines():
            rec = json.loads(line)
            if expected.setdefault(rec["prompt"], rec["sha"]) != rec["sha"]:
                raise ValueError("unstable reference " + rec["prompt"])
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    binary = str(Path(args.binary).resolve())
    overrides = dict(pair.split("=", 1) for pair in args.env)
    if any(not k.startswith("STRATA_NC_VERIFY_") and k not in (
            "STRATA_NC_PREFILL_STAGE_CACHE", "STRATA_NC_DRAFT_TP", "STRATA_NC_FUSED_AR_VERIFY")
           for k in overrides):
        parser.error("Only verify, draft TP, fused verify AR and prefill stage cache overrides are supported")
    if oracle:
        path = args.trajectory.resolve() if args.trajectory else (
            Path(p.BUILD) / "results-opt/phase11_3/oracle_C/english_fast_C_320.ids")
        tokens = list(map(int, path.read_text().split()))
        ids = list(map(int, subprocess.check_output(
            [p.RENDER, p.UNC_MODEL, "chat", "none", p.DIAG + "/english.txt"], text=True).split()))
        gen = 201
        if tokens[:len(ids)] != ids or len(tokens) < len(ids) + gen:
            raise ValueError("oracle must contain rendered prefix and continuation")
        overrides.update(STRATA_NC_SPEC_ORACLE_FILE=str(path), STRATA_NC_SPEC_ORACLE_MODE=args.mode,
                         STRATA_NC_SPEC_ORACLE_ACCEPT_PCT="100", STRATA_NC_MTP_ROUND_TIMING="1",
                         STRATA_NC_MTP_POLICY_FORCE="d1,d2,d3,d4,d5")
    cfg = p.base_config(target="uncensored", variant="off" if args.mode == "off" else args.variant,
                        mtp_gguf=p.STOCK_MTP, profile=args.profile, extra_env=overrides)
    cmd, extra, _ = p.load_spec(cfg)
    env = {k: os.environ[k] for k in p.BASE_ENV_KEYS if k in os.environ}
    env.update(extra)
    (out / "config.json").write_text(json.dumps(dict(binary=binary, sha256=p.sha256_file(binary),
        args=cmd, settings=extra, repeats=args.repeats), indent=2))
    if not oracle:
        cases = [c["request"] for c in p.build_finalist_manifest()["cases"]
                 if c["id"].startswith("final_unc_v9_auto5_val_")]
        if args.holdout:
            prompts = {
                "ru": "Почему стекло в автобусе запотевает изнутри зимой? Объясни школьнику в четырёх предложениях.",
                "python": "Write Python code for a lazy iterator that merges two ascending integer streams, removing duplicates. Include two asserts.",
                "table": "Output only CSV with header n,square,cube and one row for each integer 4 through 17.",
                "planning": "An archive has 24 folders. Scanning each takes 5 minutes. Three scanners work simultaneously. One breaks after 15 minutes. When can scanning finish? Explain your reasoning.",
                "fiction": "In 100 words, describe a lighthouse seen from a train at dawn. Avoid dialogue and include a surprising detail.",
                "repair": "Briefly explain the bug in this JavaScript and give two different fixes with examples. const cells = Array(3).fill([]); cells[0].push(7);",
            }
            cases = []
            for label, prompt in prompts.items():
                path = out / (label + ".txt")
                path.write_text(prompt, encoding="utf-8")
                cases.append(dict(prompt_label=label, prompt_kind="chat", prompt_path=str(path), gen=160))
        cache = {"prompts": {}, "trusted": p.load_trusted_models()}
        inputs = [(req["prompt_label"], p.render_request_ids(req, cfg, cache), req["gen"]) for req in cases]
    else:
        inputs = [("oracle", ids, gen)]
    client = p.ServeClient([binary, *cmd, "--serve"], env, p.BUILD, out / "run.err")
    records = []
    try:
        for i in range(args.repeats + 1):
            for name, prefix, count in inputs:
                client.reset()
                res = client.generate(",".join(map(str, prefix)), count, 0, 1, .005, 0, 42)
                stats = res["stats"]
                if (res["error"] or not stats or stats["reused"] or not stats["fresh"]
                        or not res["tokens"] or len(res["tokens"]) != int(res["done"][1])
                        or bool(stats["mtp_loaded"]) != (args.mode != "off")
                        or bool(stats["mtp_steps"]) != (args.mode != "off")):
                    raise RuntimeError(res)
                if oracle and res["tokens"] != tokens[len(ids):len(ids)+gen]:
                    raise RuntimeError("oracle output diverged, see run.err")
                record = dict(rep=i, prompt=name, count=len(res["tokens"]),
                              sha=hashlib.sha256(json.dumps(res["tokens"]).encode()).hexdigest(),
                              request_ms=1000*(res["done_t"]-res["send_t"]), stats=stats)
                records.append(record)
                p.emit_jsonl_line(out / "rows.jsonl", record)
                if args.compare and expected.get(name) != record["sha"]:
                    raise RuntimeError(f"greedy output mismatch: {name} rep={i}")
    finally:
        client.stop()
    log = (out / "run.err").read_text()
    if ("chunk=192" not in log or p.check_fatal_text(log) or
            (args.mode != "off" and "dispatch=verify_direct" not in log)):
        raise RuntimeError("check effective dispatch, errors or fallback in run.err")
    if oracle:
        rows = [p.parse_kv(line) for line in log.splitlines()
                if "[mtp-time]" in line]
        if len(rows) != 50 * (args.repeats + 1) or any(
                r["vlen"] != 2 + i % 5 or r["accepted"] != r["vlen"]-1 for i, r in enumerate(rows)):
            raise RuntimeError("incomplete or rejected oracle rounds")
        for t in range(2, 7):
            times = [r["round_ms"] for r in rows[50:] if r["vlen"] == t]
            print(t, len(times), round(statistics.median(times), 4), round(statistics.mean(times), 4))
    else:
        for i in range(1, args.repeats + 1):
            print(i, round(sum(r["request_ms"] for r in records if r["rep"] == i), 2))


if __name__ == "__main__":
    main()
