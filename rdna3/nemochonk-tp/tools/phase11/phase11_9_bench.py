#!/usr/bin/env python3
"""Phase 11.9 persistent six-write runner: off, fixed d1-d5, adaptive and auto."""
import argparse
import json
import os
from pathlib import Path
import re
import statistics

import phase11_6_experiment as p


VARIANTS = ("off", "d1", "d2", "d3", "d4", "d5", "auto5", "auto5s", "adapt", "loaded0")
TIMING_RE = re.compile(
    r"\[mtp-time\] vlen=(\d+) accepted=(\d+) lookup=(\d+) depth=(\d+) "
    r"draft_ms=([0-9.]+) target_submit_ms=([0-9.]+) verify_wait_ms=([0-9.]+) "
    r"rollback_refresh_ms=([0-9.]+) round_ms=([0-9.]+)")


def report(rows):
    for name in sorted({r["id"] for r in rows}) + ["total"]:
        subset = [r for r in rows if name == "total" or r["id"] == name]
        n = sum(r["gen_tokens"] - 1 for r in subset)
        ms = sum(r["engine_decode_ms"] for r in subset)
        acc = sum(r["mtp_accepted"] for r in subset)
        drafted = sum(r["mtp_drafted"] for r in subset)
        print(name, n, round(ms, 2), round(n * 1000 / ms, 2),
              f"acc={acc}/{drafted}", flush=True)


def compare(rows, reference):
    """Require exact replay only for fixed schedules of the same variant."""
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


def round_summary(log_path, measured_rows=None):
    rows = []
    for line in log_path.read_text(errors="replace").splitlines():
        m = TIMING_RE.search(line)
        if m:
            vals = [float(x) for x in m.groups()]
            rows.append(dict(vlen=int(vals[0]), accepted=int(vals[1]), lookup=int(vals[2]),
                             depth=int(vals[3]), draft_ms=vals[4], target_submit_ms=vals[5],
                             verify_wait_ms=vals[6], rollback_refresh_ms=vals[7], round_ms=vals[8]))
    # The excluded 64-token warmup emits [mtp-time] rounds too. Its round count
    # is the log total minus the MTP steps reported in the measured row stats.
    if measured_rows:
        measured_steps = sum(int(r.get("stats", {}).get("mtp_steps", 0)) for r in measured_rows)
        warm_rounds = max(0, len(rows) - measured_steps)
        rows = rows[warm_rounds:]
    out = {}
    if not rows:
        return out
    for key in ("draft_ms", "target_submit_ms", "verify_wait_ms", "rollback_refresh_ms", "round_ms"):
        vals = sorted(r[key] for r in rows)
        out[key] = {"median": round(statistics.median(vals), 4),
                    "mean": round(statistics.mean(vals), 4),
                    "p10": round(vals[len(vals) // 10], 4),
                    "p90": round(vals[len(vals) * 9 // 10], 4)}
    out["rounds"] = len(rows)
    out["vlen"] = sorted({r["vlen"] for r in rows})
    out["accepted_hist"] = {str(a): sum(1 for r in rows if r["accepted"] == a)
                            for a in sorted({r["accepted"] for r in rows})}
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--binary", default=p.BIN)
    parser.add_argument("--variant", choices=VARIANTS, default="d2")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--tasks", nargs="+", help="Subset of the six write task labels")
    parser.add_argument("--gen", type=int, default=400)
    parser.add_argument("--compare", type=Path, help="Require token and acceptance parity for fixed schedules")
    parser.add_argument("--env", action="append", default=[])
    parser.add_argument("--round-timing", action="store_true")
    parser.add_argument("--no-warmup", action="store_true")
    args = parser.parse_args()
    if args.compare and args.variant.startswith("auto"):
        parser.error("Use a fixed schedule for exact replay")
    if args.compare and args.variant == "adapt":
        parser.error("Use a fixed schedule for exact replay")
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Duplicate seed")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    overrides = dict(pair.split("=", 1) for pair in args.env)
    if any(not (k.startswith("STRATA_NC_") or k.startswith("NCX_")) for k in overrides):
        parser.error("Expected STRATA_NC_ or NCX_ settings")
    if args.round_timing:
        overrides.setdefault("STRATA_NC_MTP_ROUND_TIMING", "1")
    lookup = 3 if args.variant == "auto5s" else 0
    cfg = p.base_config(target="uncensored", variant=args.variant, mtp_gguf=p.STOCK_MTP,
                        profile="C", lookup=lookup, extra_env=overrides)
    cmd, extra, _ = p.load_spec(cfg)
    env = {k: os.environ[k] for k in p.BASE_ENV_KEYS if k in os.environ}
    env.update(extra)
    binary = str(Path(args.binary).resolve())
    (out / "config.json").write_text(json.dumps(dict(
        binary=binary, sha256=p.sha256_file(binary), args=cmd, settings=extra,
        seeds=args.seeds, tasks=args.tasks, gen=args.gen), indent=2))
    cache = {"prompts": {}, "trusted": p.load_trusted_models()}
    inputs = []
    for case in p.build_finalist_manifest()["cases"]:
        if case["id"].startswith("final_unc_v9_auto5_write_"):
            req = case["request"]
            if args.tasks and req["prompt_label"] not in args.tasks:
                continue
            inputs.append((req, p.render_request_ids(req, cfg, cache)))
    if not inputs:
        raise ValueError("No matching write fixtures")
    client = p.ServeClient([binary, *cmd, "--serve"], env, p.BUILD, out / "run.err")
    rows = []
    try:
        warm = [None] if args.no_warmup else [None, *args.seeds]
        for seed in warm:
            for req, ids in inputs[:1] if seed is None else inputs:
                client.reset()
                run = dict(req, seed=41 if seed is None else seed,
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
    log_path = out / "run.err"
    log_text = log_path.read_text(errors="replace")
    if p.check_fatal_text(log_text):
        raise RuntimeError("see run.err")
    report(rows)
    if "STRATA_NC_MTP_ROUND_TIMING" in extra or args.round_timing:
        summary = round_summary(log_path, rows)
        (out / "round_summary.json").write_text(json.dumps(summary, indent=2))
        print("round_summary", json.dumps(summary))
    if args.compare:
        compare(rows, args.compare)


if __name__ == "__main__":
    main()
