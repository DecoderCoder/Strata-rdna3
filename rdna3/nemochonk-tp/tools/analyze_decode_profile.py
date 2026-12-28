#!/usr/bin/env python3
"""Critical-path summary for a rocprofv3 raw-decode kernel/copy trace."""
import argparse
import csv
import json
from collections import defaultdict


def merge_stats(intervals, lo, hi):
    clipped = []
    for s, e in intervals:
        s = max(s, lo)
        e = min(e, hi)
        if e > s:
            clipped.append((s, e))
    clipped.sort()
    merged = []
    total_overlap_ns = 0
    raw_sum = 0
    for s, e in clipped:
        raw_sum += e - s
        if not merged or s > merged[-1][1]:
            merged.append([s, e])
        else:
            if e > merged[-1][1]:
                merged[-1][1] = e
    union = sum(e - s for s, e in merged)
    gaps = []
    cur = lo
    for s, e in merged:
        if s > cur:
            gaps.append((cur, s))
        cur = max(cur, e)
    if cur < hi:
        gaps.append((cur, hi))
    return {
        "window_ms": (hi - lo) / 1e6,
        "union_busy_ms": union / 1e6,
        "raw_kernel_sum_ms": raw_sum / 1e6,
        "overlap_ms": (raw_sum - union) / 1e6,
        "idle_gap_ms": (hi - lo - union) / 1e6,
        "busy_pct": 100.0 * union / (hi - lo),
        "gap_count": len(gaps),
        "max_gap_ms": (max((e - s for s, e in gaps), default=0)) / 1e6,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kernel-csv", required=True)
    ap.add_argument("--copy-csv", default=None)
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    rows = []
    with open(args.kernel_csv, newline="", encoding="utf-8", errors="replace") as f:
        for r in csv.DictReader(f):
            try:
                rows.append({
                    "agent": r["Agent_Id"],
                    "stream": r.get("Stream_Id", ""),
                    "name": r["Kernel_Name"],
                    "start": int(r["Start_Timestamp"]),
                    "end": int(r["End_Timestamp"]),
                    "vgpr": r.get("VGPR_Count", ""),
                    "sgpr": r.get("SGPR_Count", ""),
                    "wgx": r.get("Workgroup_Size_X", ""),
                    "gridx": r.get("Grid_Size_X", ""),
                })
            except (KeyError, ValueError):
                continue
    anchors = [r for r in rows if "k_mxfp4_w1_act_direct_t1" in r["name"]]
    if not anchors:
        raise SystemExit("no direct_t1 decode anchors found")
    lo = min(r["start"] for r in anchors)
    hi = max(r["end"] for r in rows)
    steps = len(anchors) / 2.0 / 28.0  # two ranks, 28 MoE layers per forward
    sel = [r for r in rows if r["start"] >= lo and r["end"] <= hi]
    agents = sorted({r["agent"] for r in sel})
    report = {
        "window_ms": (hi - lo) / 1e6,
        "inferred_decode_forward_steps": round(steps, 2),
        "kernel_rows": len(sel),
        "agents": {},
        "top_kernels_by_agent": {},
    }
    for ag in agents:
        ar = [r for r in sel if r["agent"] == ag]
        report["agents"][ag] = merge_stats(
            [(r["start"], r["end"]) for r in ar], lo, hi)
        agg = defaultdict(lambda: [0, 0.0, 0.0])
        for r in ar:
            base = r["name"]
            # keep template suffix so FusedAr vs plain are distinct
            for prefix in ("void strata::nemochonk::s8k::", "void strata::nemochonk::",
                           "strata::nemochonk::"):
                if base.startswith(prefix):
                    base = base[len(prefix):]
                    break
            base = base.split("(")[0]
            d = (r["end"] - r["start"]) / 1e6
            v = agg[base]
            v[0] += 1
            v[1] += d
            v[2] = max(v[2], d)
        top = []
        for name, (calls, total, mx) in sorted(agg.items(), key=lambda kv: -kv[1][1])[:24]:
            top.append({"kernel": name, "calls": calls, "sum_ms": round(total, 3),
                        "pct_busy": round(100.0 * total / (report["agents"][ag]["union_busy_ms"] or 1), 2),
                        "avg_us": round(1000.0 * total / calls, 2) if calls else 0,
                        "max_us": round(1000.0 * mx, 2)})
        report["top_kernels_by_agent"][ag] = top
    # Sum versions sharing a stem, for high-level categories.
    cats = defaultdict(float)
    for r in sel:
        n = r["name"]
        d = (r["end"] - r["start"]) / 1e6
        if "k_q4_gemv_256" in n:
            cats["q4_gemv_fused_ar" if "true>" in n else "q4_gemv_plain"] += d
        elif "k_mxfp4_w1_act_direct_t1" in n:
            cats["routed_w1"] += d
        elif "k_mxfp4_w2_accum_direct_t1" in n:
            cats["routed_w2"] += d
        elif "wide_read_rmsnorm" in n or "wide_write" in n:
            cats["wide_norm_write"] += d
        elif "k_s8k_act_prep" in n:
            cats["act_prep"] += d
        elif "router_topk" in n:
            cats["router_topk"] += d
        elif "gdp_" in n:
            cats["gdp"] += d
        elif "mqa" in n or "kv_cache" in n or "idx_" in n or "layernorm" in n:
            cats["attention_kv"] += d
        elif "argmax" in n or "embed" in n or "clamped_relu" in n or "rmsnorm" in n:
            cats["small_misc"] += d
    report["category_sum_ms_both_agents"] = {k: round(v, 3) for k, v in sorted(cats.items(), key=lambda kv: -kv[1])}
    if args.copy_csv:
        copies = []
        with open(args.copy_csv, newline="", encoding="utf-8", errors="replace") as f:
            for r in csv.DictReader(f):
                try:
                    s = int(r.get("Start_Timestamp", "0")); e = int(r.get("End_Timestamp", "0"))
                    if e >= lo and s <= hi:
                        copies.append({"agent": r.get("Agent_Id", ""), "dir": r.get("Direction", ""),
                                       "s": max(s, lo), "e": min(e, hi),
                                       "name": r.get("Name", r.get("Copy_Name", ""))})
                except ValueError:
                    continue
        crep = defaultdict(lambda: [0, 0.0, 0.0])
        for c in copies:
            key = (c["agent"], c["dir"])
            crep[key][0] += 1
            d = (c["e"] - c["s"]) / 1e6
            crep[key][1] += d
            crep[key][2] = max(crep[key][2], d)
        report["memory_copies_in_window"] = [
            {"agent": k[0], "direction": k[1], "calls": v[0], "sum_ms": round(v[1], 3),
             "max_us": round(v[2] * 1000.0, 2)} for k, v in crep.items()]
    text = json.dumps(report, indent=2)
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            f.write(text)
    print(text)


if __name__ == "__main__":
    main()
