#!/usr/bin/env python3
"""Summarize Phase 11.4 benchmark result.json trees (medians/ranges, hashes, policy)."""
from __future__ import annotations
import argparse, json, pathlib, statistics
from collections import defaultdict


def med(vals):
    return statistics.median(vals) if vals else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("roots", nargs="+")
    ap.add_argument("--json-out", default="")
    a = ap.parse_args()
    rows = []
    for root_s in a.roots:
        root = pathlib.Path(root_s)
        for f in sorted(root.rglob("result.json")):
            try:
                r = json.loads(f.read_text(encoding="utf-8"))
            except Exception:
                continue
            if "pair" not in r or "tag" not in r:
                continue
            r["_file"] = str(f)
            r["_root"] = str(root)
            rows.append(r)
    groups = defaultdict(list)
    for r in rows:
        groups[(r.get("_root"), r.get("tag"))].append(r)
    out = []
    for (root, tag), rs in sorted(groups.items()):
        tps = [r["decode_tps"] for r in rs if r.get("decode_tps") is not None]
        tgs = [r["tg_s"] for r in rs if r.get("tg_s") is not None]
        toks = [r.get("tg_tokens") for r in rs if r.get("tg_tokens") is not None]
        acc = [r.get("mtp_accept_pct") for r in rs if r.get("mtp_accept_pct") is not None]
        hashes = sorted({r.get("output_sha256") for r in rs if r.get("output_sha256")})
        summaries = [r.get("policy_summary", {}) for r in rs]
        # aggregate policy time by depth across occurrences
        time_by_depth = defaultdict(float)
        acc_src = defaultdict(float)
        draft_src = defaultdict(float)
        rounds = 0
        for s in summaries:
            if not s:
                continue
            rounds += int(s.get("rounds", 0) or 0)
            for k, v in (s.get("time_ms_by_depth") or {}).items():
                try:
                    time_by_depth[k] += float(v)
                except Exception:
                    pass
            for k, v in (s.get("accepted_by_source") or {}).items():
                try:
                    acc_src[k] += float(v)
                except Exception:
                    pass
            for k, v in (s.get("drafted_by_source") or {}).items():
                try:
                    draft_src[k] += float(v)
                except Exception:
                    pass
        agg_tokens = sum(t or 0 for t in toks)
        agg_tg_s = sum(t for t in tgs) if tgs else 0.0
        rec = {
            "root": root, "tag": tag, "variant": rs[0].get("variant"),
            "workload": rs[0].get("workload"), "prompt_label": rs[0].get("prompt_label"),
            "profile": rs[0].get("profile"), "kv": rs[0].get("kv"),
            "gen": rs[0].get("gen"), "n": len(rs),
            "tps_median": med(tps), "tps_min": min(tps) if tps else None,
            "tps_max": max(tps) if tps else None,
            "tg_s_median": med(tgs), "tg_tokens": toks,
            "aggregate_tps": (agg_tokens / agg_tg_s) if agg_tg_s > 0 else None,
            "accept_pct_median": med(acc) if acc else None,
            "mtp_accepted": [r.get("mtp_accepted") for r in rs],
            "mtp_drafted": [r.get("mtp_drafted") for r in rs],
            "output_hashes": hashes,
            "hashes_equal": len(hashes) <= 1,
            "rss_kib_max": max([r.get("rss_kib") or 0 for r in rs]) or None,
            "layouts": rs[0].get("layouts"),
            "policy_rounds": [int(s.get("rounds", 0) or 0) for s in summaries if s],
            "policy_time_ms_by_depth": dict(time_by_depth),
            "policy_emitted": [s.get("emitted") for s in summaries if s],
            "policy_committed": [s.get("committed") for s in summaries if s],
            "policy_controller_ms": [s.get("controller_ms") for s in summaries if s],
            "policy_probes": [s.get("probes") for s in summaries if s],
            "policy_backoffs": [s.get("backoffs") for s in summaries if s],
            "policy_losses": [s.get("losses") for s in summaries if s],
            "policy_accepted": dict(acc_src),
            "policy_drafted": dict(draft_src),
            "load_s_median": med([r.get("load_s") for r in rs if r.get("load_s") is not None]),
        }
        out.append(rec)
    if a.json_out:
        pathlib.Path(a.json_out).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    for rec in out:
        print(f"{pathlib.Path(rec['root']).name}/{rec['tag']}: n={rec['n']} "
              f"tps={rec['tps_median']} [{rec['tps_min']},{rec['tps_max']}] "
              f"agg={rec['aggregate_tps']} acc={rec['accept_pct_median']} "
              f"hashes={len(rec['output_hashes'])} rss={rec['rss_kib_max']}")
    print(f"groups={len(out)} runs={len(rows)}")


if __name__ == "__main__":
    main()
