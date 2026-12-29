#!/usr/bin/env python3
"""Summarize teacher-forced MTP probe CSVs (greedy top-1 and distribution metrics)."""
import csv, json, pathlib, sys

def summarize(path):
    rows = []
    with open(path, newline='') as f:
        for r in csv.DictReader(f):
            rows.append(r)
    out = {'rows': len(rows), 'by_depth': {}}
    for d in sorted({int(r['depth']) for r in rows}):
        rr = [r for r in rows if int(r['depth']) == d]
        n = len(rr)
        if not n: continue
        def rate(k): return sum(int(r[k]) for r in rr) / n
        def avg(k): return sum(float(r[k]) for r in rr) / n
        out['by_depth'][str(d)] = {
            'n': n,
            'target_eq_actual': round(rate('target_eq_actual'), 4),
            'draft_eq_target': round(rate('draft_eq_target'), 4),
            'draft_eq_actual': round(rate('draft_eq_actual'), 4),
            'top5_overlap_mean': round(avg('top5_overlap'), 3),
            'top10_overlap_mean': round(avg('top10_overlap'), 3),
            'kl_target_draft_mean': round(avg('kl_t_d'), 4),
            'logit_mae_mean': round(avg('logit_mae'), 4),
            'target_margin_mean': round(avg('target_margin'), 4),
            'draft_margin_mean': round(avg('draft_margin'), 4),
        }
    return out

if __name__ == '__main__':
    allout = {}
    for a in sys.argv[1:]:
        p = pathlib.Path(a)
        allout[p.name] = summarize(p)
    print(json.dumps(allout, indent=2))
