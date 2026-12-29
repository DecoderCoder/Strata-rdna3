#!/usr/bin/env python3
"""Summarize Phase 11.3 bench results.json files (median/min/max/spread)."""
from __future__ import annotations
import argparse, json, pathlib, statistics


def med(vals):
    vals = sorted(v for v in vals if isinstance(v, (int, float)))
    if not vals:
        return None
    return statistics.median(vals)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results", nargs="+")
    a = ap.parse_args()
    for path in a.results:
        p = pathlib.Path(path)
        if p.is_dir():
            p = p / "results.json"
        data = json.loads(p.read_text())
        recs = data["records"] if isinstance(data, dict) and "records" in data else data
        print(f"## {p}")
        groups = {}
        for r in recs:
            groups.setdefault(r["tag"], []).append(r)
        for tag, rs in sorted(groups.items()):
            def stat(key):
                vals = [r.get(key) for r in rs if isinstance(r.get(key), (int, float))]
                if not vals:
                    return "-"
                m = statistics.median(vals)
                if len(vals) == 1:
                    return f"{m:.2f}"
                return f"{m:.2f} [{min(vals):.2f},{max(vals):.2f}]"
            hashes = sorted({r.get("output_sha256", "")[:16] for r in rs})
            rss = [r["rss_kib"] / 1024.0 for r in rs if r.get("rss_kib")]
            print(f"{tag:24s} n={len(rs):2d} tps={stat('decode_tps'):>18s} "
                  f"tg_s={stat('tg_s'):>16s} acc%={stat('mtp_accept_pct'):>16s} "
                  f"tok/rnd={stat('mtp_tokens_per_round'):>14s} "
                  f"rss_MiB={med(rss) or 0:.0f} hashes={','.join(hashes)}")
            rs_ = [r.get("round_summary", {}) for r in rs if r.get("round_summary")]
            if rs_:
                keys = sorted(rs_[0].keys())
                parts = []
                for k in keys:
                    vals = [rr[k]["median"] for rr in rs_ if k in rr]
                    if vals:
                        parts.append(f"{k}={med(vals):.3f}")
                print("   rounds median: " + " ".join(parts))


if __name__ == "__main__":
    main()
