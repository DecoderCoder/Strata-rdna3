#!/usr/bin/env python3
"""Independent held-out sampled prompts for Phase 11.9 (not the write workload)."""
import argparse
import json
import os
from pathlib import Path

import phase11_6_experiment as p

PROMPTS = {
    "ru_explain": (
        "Почему зимой стёкла в автобусе запотевают изнутри? Объясни школьнику "
        "в четырёх предложениях."),
    "py_merge": (
        "Write Python code for a lazy iterator that merges two ascending integer "
        "streams and removes duplicates. Include two asserts."),
    "csv_table": (
        "Output only CSV with header n,square,cube and one row for each integer 4 "
        "through 17."),
    "planning": (
        "An archive has 24 folders. Scanning each takes 5 minutes. Three scanners "
        "work simultaneously. One breaks after 15 minutes. When can scanning "
        "finish? Explain your reasoning."),
    "prose": (
        "In 100 words, describe a lighthouse seen from a train at dawn. Avoid "
        "dialogue and include a surprising detail."),
    "js_fix": (
        "Briefly explain the bug in this JavaScript and give two different fixes "
        "with examples. const cells = Array(3).fill([]); cells[0].push(7);"),
}


def report(rows):
    for name in sorted({r["id"] for r in rows}) + ["total"]:
        subset = [r for r in rows if name == "total" or r["id"] == name]
        n = sum(r["gen_tokens"] - 1 for r in subset)
        ms = sum(r["engine_decode_ms"] for r in subset)
        total_ms = sum(r["total_request_ms"] for r in subset)
        print(name, n, round(ms, 2), round(n * 1000 / ms, 2),
              "request_ms", round(total_ms, 2), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--binary", default=p.BIN)
    ap.add_argument("--variant", choices=("off", "d1", "d2", "d3", "auto5"), default="d2")
    ap.add_argument("--seeds", nargs="+", type=int, default=[45])
    ap.add_argument("--gen", type=int, default=160)
    ap.add_argument("--env", action="append", default=[])
    args = ap.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    overrides = dict(pair.split("=", 1) for pair in args.env)
    cfg = p.base_config(target="uncensored", variant=args.variant, mtp_gguf=p.STOCK_MTP,
                        profile="C", lookup=0, extra_env=overrides)
    cmd, extra, _ = p.load_spec(cfg)
    env = {k: os.environ[k] for k in p.BASE_ENV_KEYS if k in os.environ}
    env.update(extra)
    binary = str(Path(args.binary).resolve())
    (out / "config.json").write_text(json.dumps(dict(
        binary=binary, sha256=p.sha256_file(binary), args=cmd, settings=extra,
        seeds=args.seeds, gen=args.gen), indent=2))
    cache = {"prompts": {}, "trusted": p.load_trusted_models()}
    inputs = []
    for label, text in PROMPTS.items():
        path = out / (label + ".txt")
        path.write_text(text, encoding="utf-8")
        req = dict(prompt_label=label, prompt_kind="chat", prompt_path=str(path),
                   reasoning="none", gen=args.gen, temp=1.0, top_p=0.95,
                   min_p=0.005, top_k=0, seed=args.seeds[0])
        inputs.append((req, p.render_request_ids(req, cfg, cache)))
    client = p.ServeClient([binary, *cmd, "--serve"], env, p.BUILD, out / "run.err")
    rows = []
    try:
        for seed in [None, *args.seeds]:
            for req, ids in inputs[:1] if seed is None else inputs:
                client.reset()
                run = dict(req, seed=45 if seed is None else seed,
                           gen=64 if seed is None else args.gen)
                row = p.run_case_on_client(client, {"id": req["prompt_label"]}, cfg, run, ids,
                                           {"config_id": args.variant}, out, cache)
                if not row["valid"] or row["engine_decode_ms"] <= 0:
                    raise RuntimeError(row["invalid_reason"])
                if seed is not None:
                    rows.append(row)
                    p.emit_jsonl_line(out / "rows.jsonl", row)
            if seed is not None:
                report(rows[-len(inputs):])
    finally:
        client.stop()
    if p.check_fatal_text((out / "run.err").read_text(errors="replace")):
        raise RuntimeError("see run.err")
    report(rows)


if __name__ == "__main__":
    main()
