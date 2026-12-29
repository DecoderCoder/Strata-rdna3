#!/usr/bin/env python3
"""Summarize Phase 11.6 cases.jsonl by load config and task."""
import argparse, json, pathlib, statistics


def label(cfg):
    s = f"{cfg.get('target')}:{cfg.get('variant')}"
    if cfg.get("profile") and cfg.get("profile") != "C":
        s += f":{cfg['profile']}"
    if cfg.get("mtp_gguf"):
        base = pathlib.Path(cfg["mtp_gguf"]).name
        if "v10" in base:
            s += ":v10"
        elif base.endswith(".mtp"):
            s += ":v9"
    if cfg.get("extra_env", {}).get("STRATA_NC_MTP_DEFER_OFF") == "1":
        s += "+defer"
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    a = ap.parse_args()
    p = pathlib.Path(a.dir)
    recs = [json.loads(x) for x in open(p / "cases.jsonl", encoding="utf-8") if x.strip()]
    valid = [r for r in recs if r.get("valid")]
    invalid = [r for r in recs if not r.get("valid")]
    by = {}
    order = []
    for r in valid:
        lb = label(r["config"])
        task = r["request"]["prompt_label"]
        if lb not in by:
            by[lb] = {}; order.append(lb)
        by[lb].setdefault(task, []).append(r)
    print(f"records={len(recs)} valid={len(valid)} invalid={len(invalid)}")
    for lb in order:
        rows = []
        for task, rs in by[lb].items():
            n = len(rs)
            req = statistics.mean(r["total_request_ms"] for r in rs)
            dec = statistics.mean(r["decode_tps"] for r in rs if r.get("decode_tps"))
            ttft = statistics.mean(r["consumer_ttft_ms"] for r in rs if r.get("consumer_ttft_ms") is not None)
            pre = statistics.mean(r["internal_prefill_ms"] for r in rs)
            dt = statistics.mean(r["engine_decode_ms"] for r in rs)
            tokens = sum(r["gen_tokens"] for r in rs)
            acc = sum(r["mtp_accepted"] or 0 for r in rs)
            dr = sum(r["mtp_drafted"] or 0 for r in rs)
            hashes = sorted({r["output_sha256"][:12] for r in rs})
            rows.append((task, n, tokens, req, dec, ttft, pre, dt, acc, dr, hashes))
        total_req = sum(r[3] * r[1] for r in rows)
        total_tok = sum(r[2] for r in rows)
        total_dt = sum(r[7] * r[1] for r in rows)
        print(f"\n## {lb}")
        print("| task | n | tokens | req_ms | decode_tps | consumer_ttft_ms | prefill_ms | decode_ms | acc/draft | hash |")
        print("|---|---:|---:|---:|---:|---:|---:|---:|---|---|")
        for task, n, tokens, req, dec, ttft, pre, dt, acc, dr, hashes in rows:
            print(f"| {task} | {n} | {tokens} | {req:.1f} | {dec:.2f} | {ttft:.1f} | {pre:.1f} | {dt:.1f} | {acc}/{dr} | {','.join(hashes)} |")
        print(f"TOTAL tokens={total_tok} request_ms_sum={total_req:.1f} decode_ms_sum={total_dt:.1f}")
        writes = [r for r in rows if r[0].startswith("write_")]
        if writes:
            no_edit = [r for r in writes if r[0] != "write_edit_a_file"]
            print("WRITES request_ms_sum={:.1f} tokens={} no_edit_ms_sum={:.1f}".format(
                sum(r[3] * r[1] for r in writes), sum(r[2] for r in writes),
                sum(r[3] * r[1] for r in no_edit)))
    if invalid:
        print("\nINVALID:")
        for r in invalid:
            print(r["id"], r.get("invalid_reason"))


if __name__ == "__main__":
    main()
