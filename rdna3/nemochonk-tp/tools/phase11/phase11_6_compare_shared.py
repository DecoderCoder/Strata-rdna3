#!/usr/bin/env python3
"""Compare two Strata NCLOGIT1 teacher-forced captures and MTP probe CSVs."""
import argparse, csv, json, math, struct
from pathlib import Path


def read_strata(path):
    rows_by_step = {}
    with open(path, "rb") as f:
        if f.read(8) != b"NCLOGIT1":
            raise ValueError("bad NCLOGIT1 magic")
        while True:
            h = f.read(20)
            if not h:
                break
            step, rank, lv, pos, chunk = struct.unpack("<5I", h)
            b = f.read(lv * 4)
            if len(b) != lv * 4:
                raise ValueError("short logit row")
            rows_by_step.setdefault(step, {})[rank] = (pos, chunk, struct.unpack("<%df" % lv, b))
    rows = []
    for step in sorted(rows_by_step):
        ranks = rows_by_step[step]
        assert sorted(ranks) == [0, 1], (step, sorted(ranks))
        p0, c0, a = ranks[0]
        p1, c1, b = ranks[1]
        assert p0 == p1 and c0 == c1
        rows.append({"step": step, "pos": p0, "chunk": c0, "logits": a + b})
    return rows


def row_metrics(a, b):
    ma = max(a); mb = max(b)
    lsa = ma + math.log(sum(math.exp(x - ma) for x in a))
    lsb = mb + math.log(sum(math.exp(x - mb) for x in b))
    kld_ab = kld_ba = 0.0
    sq = 0.0
    sa = sb = saa = sbb = sab = 0.0
    for x, y in zip(a, b):
        lpa = x - lsa; lpb = y - lsb
        px = math.exp(lpa); py = math.exp(lpb)
        if px > 0: kld_ab += px * (lpa - lpb)
        if py > 0: kld_ba += py * (lpb - lpa)
        d = x - y; sq += d * d
        sa += x; sb += y; saa += x * x; sbb += y * y; sab += x * y
    n = len(a)
    cov = sab - sa * sb / n
    va = saa - sa * sa / n; vb = sbb - sb * sb / n
    corr = cov / math.sqrt(va * vb) if va > 0 and vb > 0 else 0.0
    return {
        "kl_a_to_b": kld_ab, "kl_b_to_a": kld_ba,
        "rmse": math.sqrt(sq / n), "corr": corr,
    }


def top_info(a):
    idx = sorted(range(len(a)), key=lambda i: a[i], reverse=True)[:5]
    return {"top1": idx[0], "top5": idx, "margin": a[idx[0]] - a[idx[1]],
            "top1_logit": a[idx[0]], "top2_logit": a[idx[1]]}


def compare_logits(path_a, path_b, label_a, label_b):
    ra = read_strata(path_a); rb = read_strata(path_b)
    assert len(ra) == len(rb), (len(ra), len(rb))
    rows = []
    for i, (x, y) in enumerate(zip(ra, rb)):
        assert x["pos"] == y["pos"], (i, x["pos"], y["pos"])
        ta = top_info(x["logits"]); tb = top_info(y["logits"])
        m = row_metrics(x["logits"], y["logits"])
        ov5 = len(set(ta["top5"]) & set(tb["top5"]))
        rows.append({
            "row": i, "pos": x["pos"],
            f"{label_a}_top1": ta["top1"], f"{label_b}_top1": tb["top1"],
            "top1_match": ta["top1"] == tb["top1"], "top5_overlap": ov5,
            f"{label_a}_margin": ta["margin"], f"{label_b}_margin": tb["margin"],
            f"{label_a}_top1_logit": ta["top1_logit"], f"{label_b}_top1_logit": tb["top1_logit"],
            **m,
        })
    out = {"rows": len(rows), "rows_top1_match": sum(r["top1_match"] for r in rows),
           "mean_kl_a_to_b": sum(r["kl_a_to_b"] for r in rows) / len(rows),
           "mean_kl_b_to_a": sum(r["kl_b_to_a"] for r in rows) / len(rows),
           "mean_rmse": sum(r["rmse"] for r in rows) / len(rows),
           "mean_corr": sum(r["corr"] for r in rows) / len(rows),
           "mean_margin_a": sum(r[f"{label_a}_margin"] for r in rows) / len(rows),
           "mean_margin_b": sum(r[f"{label_b}_margin"] for r in rows) / len(rows),
           "detail": rows}
    return out


def summarize_probe(path):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    by_depth = {}
    for r in rows:
        d = int(r["depth"])
        by_depth.setdefault(d, []).append(r)
    out = {"rows": len(rows), "by_depth": {}}
    for d in sorted(by_depth):
        rs = by_depth[d]
        n = len(rs)
        out["by_depth"][d] = {
            "rows": n,
            "draft_eq_target": sum(int(r["draft_eq_target"]) for r in rs) / n,
            "draft_eq_actual": sum(int(r["draft_eq_actual"]) for r in rs) / n,
            "target_eq_actual": sum(int(r["target_eq_actual"]) for r in rs) / n,
            "mean_target_margin": sum(float(r["target_margin"]) for r in rs) / n,
            "mean_draft_margin": sum(float(r["draft_margin"]) for r in rs) / n,
            "mean_top5_overlap": sum(int(r["top5_overlap"]) for r in rs) / n,
            "mean_top10_overlap": sum(int(r["top10_overlap"]) for r in rs) / n,
            "mean_kl_t_to_d": sum(float(r["kl_t_d"]) for r in rs) / n,
            "mean_kl_d_to_t": sum(float(r["kl_d_t"]) for r in rs) / n,
        }
    out["all_rows"] = {
        "draft_eq_target": sum(int(r["draft_eq_target"]) for r in rows) / len(rows),
        "target_eq_actual": sum(int(r["target_eq_actual"]) for r in rows) / len(rows),
        "mean_top5_overlap": sum(int(r["top5_overlap"]) for r in rows) / len(rows),
        "mean_kl_t_to_d": sum(float(r["kl_t_d"]) for r in rows) / len(rows),
    }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    a = ap.parse_args()
    d = Path(a.dir)
    res = {
        "target_vs_target_logits": compare_logits(d / "logits_stock.bin", d / "logits_unc.bin", "stock", "unc"),
        "probe_stock": summarize_probe(d / "probe_stock.csv"),
        "probe_unc": summarize_probe(d / "probe_unc.csv"),
    }
    out = d / "comparison.json"
    out.write_text(json.dumps(res, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tv = res["target_vs_target_logits"]
    print(json.dumps({k: v for k, v in tv.items() if k != "detail"}, indent=2))
    print("probe_stock", json.dumps(res["probe_stock"], indent=2))
    print("probe_unc", json.dumps(res["probe_unc"], indent=2))


if __name__ == "__main__":
    main()
