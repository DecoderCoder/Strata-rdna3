#!/usr/bin/env python3
"""Compare Krater --diag-logits raw F32 rows with Strata NCLOGIT1 capture."""
import argparse, json, math, struct, sys
import numpy as np

V = 262144

def read_krater(path):
    rows = []
    with open(path, 'rb') as f:
        while True:
            b = f.read(V * 4)
            if not b:
                break
            if len(b) != V * 4:
                raise ValueError(f"short krater row: {len(b)}")
            rows.append(np.frombuffer(b, dtype='<f4').astype(np.float64))
    return rows

def read_strata(path):
    rows_by_step = {}
    with open(path, 'rb') as f:
        magic = f.read(8)
        if magic != b'NCLOGIT1':
            raise ValueError(f"bad strata magic {magic!r}")
        while True:
            h = f.read(20)
            if not h:
                break
            if len(h) != 20:
                raise ValueError("short strata header")
            step, rank, lv, pos, chunk = struct.unpack('<5I', h)
            b = f.read(lv * 4)
            if len(b) != lv * 4:
                raise ValueError("short strata row")
            rows_by_step.setdefault(step, {})[rank] = (pos, chunk, np.frombuffer(b, dtype='<f4').astype(np.float64))
    rows = []
    for step in sorted(rows_by_step):
        ranks = rows_by_step[step]
        assert sorted(ranks) == [0, 1], (step, sorted(ranks))
        p0, c0, a = ranks[0]
        p1, c1, b = ranks[1]
        assert p0 == p1 and c0 == c1
        rows.append((step, p0, c0, np.concatenate([a, b])))
    return rows

def softmax(x):
    x = x - np.max(x)
    e = np.exp(x)
    return e / np.sum(e)

def metrics(k, s):
    # Both are logits; softmax is shift-invariant.
    pk = softmax(k)
    ps = softmax(s)
    # KL(Krater || Strata) and KL(Strata || Krater)
    maskk = pk > 0
    masks = ps > 0
    kl_k_s = float(np.sum(pk[maskk] * (np.log(pk[maskk]) - np.log(ps[maskk]))))
    kl_s_k = float(np.sum(ps[masks] * (np.log(ps[masks]) - np.log(pk[masks]))))
    d = s - k
    rmse = float(np.sqrt(np.mean(d * d)))
    dmean = d - d.mean()
    rmse_centered = float(np.sqrt(np.mean(dmean * dmean)))
    corr = float(np.corrcoef(k, s)[0, 1])
    tk = int(np.argmax(k)); ts = int(np.argmax(s))
    topk = {}
    for n in (5, 10, 32, 100):
        ik = set(np.argsort(k)[-n:].tolist())
        is_ = set(np.argsort(s)[-n:].tolist())
        topk[str(n)] = len(ik & is_)
    # rank of Krater top-1 in Strata and vice versa
    rk = int(np.sum(s > s[tk]))
    rs = int(np.sum(k > k[ts]))
    return {
        "krater_top1": tk, "strata_top1": ts, "top1_match": tk == ts,
        "krater_top1_prob": float(pk[tk]), "strata_top1_prob": float(ps[ts]),
        "krater_top2_prob": float(np.sort(pk)[-2]), "strata_top2_prob": float(np.sort(ps)[-2]),
        "kl_krater_to_strata_nats": kl_k_s, "kl_strata_to_krater_nats": kl_s_k,
        "rmse_logits": rmse, "rmse_logits_mean_centered": rmse_centered,
        "corr_logits": corr, "krater_top1_rank_in_strata": rk, "strata_top1_rank_in_krater": rs,
        "topk_overlap": topk,
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--krater', required=True)
    ap.add_argument('--strata', required=True)
    ap.add_argument('--out', default='')
    a = ap.parse_args()
    kr = read_krater(a.krater)
    sr = read_strata(a.strata)
    n = min(len(kr), len(sr))
    out = []
    print(f"krater rows={len(kr)} strata steps={len(sr)} vocab={V}")
    for i in range(n):
        step, pos, chunk, slog = sr[i]
        m = metrics(kr[i], slog)
        m.update({"row": i, "strata_step": step, "pos": pos, "chunk": chunk})
        out.append(m)
        print(f"row{i} pos={pos}: top1 K={m['krater_top1']} S={m['strata_top1']} match={m['top1_match']} "
              f"top5/10/32/100 overlap={m['topk_overlap']['5']}/{m['topk_overlap']['10']}/{m['topk_overlap']['32']}/{m['topk_overlap']['100']} "
              f"KL(K||S)={m['kl_krater_to_strata_nats']:.4f} nats KL(S||K)={m['kl_strata_to_krater_nats']:.4f} "
              f"RMSE={m['rmse_logits']:.4f} corr={m['corr_logits']:.5f} Ktop1_rankS={m['krater_top1_rank_in_strata']}")
    if out:
        summary = {
            "rows_compared": len(out),
            "rows_top1_match": sum(1 for x in out if x['top1_match']),
            "mean_kl_krater_to_strata_nats": float(np.mean([x['kl_krater_to_strata_nats'] for x in out])),
            "mean_kl_strata_to_krater_nats": float(np.mean([x['kl_strata_to_krater_nats'] for x in out])),
            "mean_rmse_logits": float(np.mean([x['rmse_logits'] for x in out])),
            "mean_rmse_logits_mean_centered": float(np.mean([x['rmse_logits_mean_centered'] for x in out])),
            "mean_corr_logits": float(np.mean([x['corr_logits'] for x in out])),
            "rows": out,
        }
        print(json.dumps({k: v for k, v in summary.items() if k != 'rows'}, indent=2))
        if a.out:
            with open(a.out, 'w', encoding='utf-8') as f:
                json.dump(summary, f, indent=2)

if __name__ == '__main__':
    main()
