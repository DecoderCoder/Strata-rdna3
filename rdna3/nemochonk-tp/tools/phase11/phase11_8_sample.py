#!/usr/bin/env python3
"""Six low-reasoning write requests per seed, one model load, no prefix reuse."""
import argparse
import json
import os
from pathlib import Path

import phase11_6_experiment as p


def report(rows):
    for name in sorted({r["id"] for r in rows}) + ["total"]:
        subset = [r for r in rows if name == "total" or r["id"] == name]
        n = sum(r["gen_tokens"] - 1 for r in subset)
        ms = sum(r["engine_decode_ms"] for r in subset)
        print(name, n, round(ms, 2), round(n * 1000 / ms, 2), flush=True)


def compare(rows, reference):
    """Same prompt, same sampler and fixed schedule only. Auto depends on latency."""
    def key(r):
        return r["request_ids_sha256"], r["request"]["seed"]

    baseline = [json.loads(line) for line in (reference / "rows.jsonl").read_text().splitlines()]
    expected = {key(r): r for r in baseline}
    if len(expected) != len(baseline) or set(expected) != {key(r) for r in rows}:
        raise ValueError("Reference must contain the same prompt IDs and seeds")
    for r in rows:
        other = expected[key(r)]
        if (not other["valid"] or other["request"] != r["request"]
                or other["config"]["variant"] != r["config"]["variant"]
                or other["tokens"] != r["tokens"] or other["finished"] != r["finished"]
                or other["mtp_accepted"] != r["mtp_accepted"]
                or other["mtp_drafted"] != r["mtp_drafted"]):
            raise ValueError(f"Mismatch on {r['id']} seed {r['request']['seed']}")
    print(f"Matched {len(rows)} responses and acceptance counters")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--binary", default=p.BIN)
    parser.add_argument("--variant", choices=["off", "auto5", "auto5s", "d2"], default="auto5")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--compare", type=Path, help="Require token and acceptance parity for off or fixed d2")
    parser.add_argument("--env", action="append", default=[])
    args = parser.parse_args()
    if args.compare and args.variant.startswith("auto"):
        parser.error("Use a fixed schedule for exact replay")
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Duplicate seed")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    overrides = dict(pair.split("=", 1) for pair in args.env)
    if any(not k.startswith("STRATA_NC_") for k in overrides):
        parser.error("Expected STRATA_NC_ settings")
    cfg = p.base_config(target="uncensored", variant=args.variant, mtp_gguf=p.STOCK_MTP,
                        profile="C", lookup=3 if args.variant == "auto5s" else 0,
                        extra_env=overrides)
    cmd, extra, _ = p.load_spec(cfg)
    env = {k: os.environ[k] for k in p.BASE_ENV_KEYS if k in os.environ}
    env.update(extra)
    binary = str(Path(args.binary).resolve())
    (out / "config.json").write_text(json.dumps(dict(binary=binary, sha256=p.sha256_file(binary),
        args=cmd, settings=extra, seeds=args.seeds), indent=2))
    cache = {"prompts": {}, "trusted": p.load_trusted_models()}
    inputs = []
    for case in p.build_finalist_manifest()["cases"]:
        if case["id"].startswith("final_unc_v9_auto5_write_"):
            req = case["request"]
            inputs.append((req, p.render_request_ids(req, cfg, cache)))
    if len(inputs) != 6:
        raise ValueError("Expected the six Phase 11.6 write fixtures")
    client = p.ServeClient([binary, *cmd, "--serve"], env, p.BUILD, out / "run.err")
    rows = []
    try:
        for seed in [None, *args.seeds]:
            for req, ids in inputs[:1] if seed is None else inputs:
                client.reset()
                run = dict(req, seed=41 if seed is None else seed, gen=64 if seed is None else 400)
                row = p.run_case_on_client(client, {"id": req["prompt_label"]}, cfg, run, ids,
                                           {"config_id": args.variant}, out, cache)
                if not row["valid"] or row["engine_decode_ms"] <= 0:
                    raise RuntimeError(row["invalid_reason"])
                if seed is not None:
                    rows.append(row)
                    p.emit_jsonl_line(out / "rows.jsonl", row)
            if seed is not None:
                report(rows[-6:])
    finally:
        client.stop()
    if p.check_fatal_text((out / "run.err").read_text()):
        raise RuntimeError("see run.err")
    report(rows)
    if args.compare:
        compare(rows, args.compare)


if __name__ == "__main__":
    main()
