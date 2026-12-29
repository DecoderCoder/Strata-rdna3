"""Summarize original Krater --draft-log without changing the engine.

Each `R` line starts a request block; each `W T accepted suffix pre_ms verify_ms post_ms`
line is one verify window.  Print per-block window mix, median verify time by T, accepted
histogram, and per-draft-position conditional acceptance (a window with `accepted > j` and
at least j+1 drafts accepted draft j).
"""
import argparse
import collections
import json
import statistics


def parse(path):
    blocks = []
    for line in open(path, encoding="utf-8", errors="replace"):
        if line.startswith("R "):
            blocks.append({"header": line.strip(), "windows": []})
        elif line.startswith("W ") and blocks:
            a = line.split()
            if len(a) >= 7:
                blocks[-1]["windows"].append({
                    "t": int(a[1]), "accepted": int(a[2]), "suffix": int(a[3]),
                    "pre_ms": float(a[4]), "verify_ms": float(a[5]), "post_ms": float(a[6]),
                    "probs": [float(v) for v in a[7:]],
                })
    return blocks


def summarize(block):
    w = block["windows"]
    n = len(w)
    if not n:
        return {"windows": 0}
    by_t = collections.defaultdict(list)
    for x in w:
        by_t[x["t"]].append(x)
    hist = dict(sorted(collections.Counter(x["accepted"] for x in w).items()))
    width = max(x["t"] for x in w) - 1
    positions = []
    for j in range(width):
        offered = [x for x in w if x["t"] - 1 > j]
        accepted = [x for x in offered if x["accepted"] > j]
        positions.append({"draft": j + 1, "offered": len(offered), "accepted": len(accepted),
                          "pct": round(100.0 * len(accepted) / len(offered), 3) if offered else None})
    return {
        "header": block["header"], "windows": n, "accepted_hist": hist,
        "mean_t": round(statistics.mean(x["t"] for x in w), 4),
        "tokens_per_window": round(statistics.mean(x["accepted"] + 1 for x in w), 4),
        "verify_ms_median_by_t": {str(t): round(statistics.median(x["verify_ms"] for x in ws), 3) for t, ws in sorted(by_t.items())},
        "window_share_by_t": {str(t): round(len(ws) / n, 5) for t, ws in sorted(by_t.items())},
        "mean_accepted_by_t": {str(t): round(statistics.mean(x["accepted"] for x in ws), 4) for t, ws in sorted(by_t.items())},
        "mean_pre_ms_by_t": {str(t): round(statistics.mean(x["pre_ms"] for x in ws), 4) for t, ws in sorted(by_t.items())},
        "mean_post_ms_by_t": {str(t): round(statistics.mean(x["post_ms"] for x in ws), 4) for t, ws in sorted(by_t.items())},
        "mean_draft_logprob_by_t": {str(t): [round(statistics.mean(x["probs"][j] for x in ws if len(x["probs"]) > j), 4) for j in range(t - 1)]
                                     for t, ws in sorted(by_t.items()) if t > 1},
        "draft_position_acceptance": positions,
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("--names", default="conv,struct,prose")
    a = ap.parse_args()
    names = a.names.split(",")
    blocks = parse(a.log)
    out = [(names[i] if i < len(names) else str(i), summarize(b)) for i, b in enumerate(blocks)]
    print(json.dumps(dict(out), indent=1))
