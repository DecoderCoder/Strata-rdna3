#!/usr/bin/env python3
"""Phase 10 long-context teacher-forced checkpoints (8K/16K/24K/32K).

Uses the real Tekken tokenizer through the engine's fast count-only helper,
builds deterministic prompts long enough to cross each configured boundary,
captures only ~15-30 teacher-forced positions near the end of each prompt,
and compares two saved captures by exact token IDs with numerical_suite.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import subprocess
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
TOOLS = HERE.parent
sys.path.insert(0, str(TOOLS))
import numerical_suite as ns  # noqa: E402

ROOT = "/home/decode/AI/strata-rdna3"
BUILD_REL = "build-nemochonk-phase-compact"
MODEL = ns.MODEL_DEFAULT
COUNT_BIN = f"{ROOT}/{BUILD_REL}/strata-nemochonk-pr"


def count_tokens(binary: str, text: str, workdir: pathlib.Path) -> int:
    p = workdir / "_count.txt"
    p.write_text(text, encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if not k.startswith("STRATA_NC_")}
    env["LD_LIBRARY_PATH"] = ns.ROCM_LD
    env["STRATA_NC_COUNT_TOKENS_FILE"] = str(p)
    proc = subprocess.run([binary, "--model", MODEL], env=env, cwd=str(pathlib.Path(binary).parent),
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=60)
    if proc.returncode != 0:
        raise RuntimeError(f"token count failed: {proc.stderr[-1000:]}")
    for line in proc.stdout.splitlines():
        if line.startswith("TOKENS "):
            return int(line.split()[1])
    raise RuntimeError(f"no TOKENS line: {proc.stdout[-500:]}")


def make_unit(i: int) -> str:
    kind = i % 4
    if kind == 0:
        return f"Ledger entry {i}: shelf {i * 17 % 997} sensor {i * 31 % 991} team {i % 13}.\n"
    if kind == 1:
        return f"Record {i}: code {i * 7 % 991} bay {i * 19 % 983} status verified at station {i % 7}.\n"
    if kind == 2:
        return f"int route_{i:05d}(int slot) {{ return slot * {i % 29 + 3} + {i % 97}; }}\n"
    return f"JSON item {i}: {{\"id\": {i}, \"node\": \"gpu-{i % 4}\", \"active\": true}}.\n"


def build_prompt_text(count_bin: str, target_tokens: int, workdir: pathlib.Path) -> tuple[str, int]:
    units = [make_unit(i) for i in range(30000)]
    n = max(1, int(target_tokens / 12))
    best = None
    for _ in range(8):
        # Teacher mode writes one prompt per line with newlines normalized to
        # spaces; count exactly that text so token totals match the capture.
        text = "".join(units[:n]).replace("\n", " ")
        cnt = count_tokens(count_bin, text, workdir)
        best = (text, cnt, n)
        if target_tokens <= cnt <= target_tokens + 16:
            return text, cnt
        per = cnt / max(1, n)
        adjust = int(round((target_tokens - cnt) / max(per, 0.5)))
        if adjust == 0:
            adjust = 1 if cnt < target_tokens else -1
        n = max(1, n + adjust)
        if cnt > target_tokens + 16 and abs(adjust) <= 1:
            n -= 1
    # Fallback: trim characters from the tail until below upper bound.
    text = "".join(units[:n]).replace("\n", " ")
    while True:
        cnt = count_tokens(count_bin, text, workdir)
        if target_tokens <= cnt <= target_tokens + 24:
            return text, cnt
        if cnt > target_tokens + 24:
            text = text[:-32]
        else:
            text += units[0]
        if len(text) < 100:
            raise RuntimeError("prompt calibration failed")


def prepare_prompts(workdir: pathlib.Path, count_bin: str, ctx: int) -> list[dict]:
    meta_path = workdir / "prompts.json"
    if meta_path.exists():
        return json.loads(meta_path.read_text(encoding="utf-8"))
    # prefix: tokens prefilled before teacher forcing; target_total includes
    # prefix + ~15 forced positions and stays within the configured context.
    specs = [("8k_prefix", 8176, 8192), ("16k_prefix", 16368, 16384),
             ("24k_prefix", 24272, 24288), ("32k_prefix", 32720, 32736)]
    prompts = []
    for label, prefix, total_target in specs:
        if total_target > ctx:
            continue
        text, count = build_prompt_text(count_bin, total_target, workdir)
        total_engine_tokens = count + 1  # teacher mode prepends BOS
        if total_engine_tokens > ctx:
            raise RuntimeError(f"{label}: prompt {total_engine_tokens} exceeds ctx {ctx}")
        prompts.append({"label": label, "prefix": prefix, "target_total_tokens": total_target,
                        "expected_total_tokens": total_engine_tokens, "text": text})
    meta_path.write_text(json.dumps(prompts, ensure_ascii=False), encoding="utf-8")
    return prompts


def capture(binary: str, tag: str, workdir: pathlib.Path, kv: str, chunk: int, ctx: int,
            env_extra: dict, prompts_meta: list[dict], timeout: int) -> dict:
    prompts = [(p["label"], p["text"], p["prefix"]) for p in prompts_meta]
    pfile = workdir / f"teacher_{tag}.txt"
    with open(pfile, "w", encoding="utf-8") as f:
        f.write("# Phase 10 long-context teacher-forced checkpoints.\n")
        for label, text, prefix in prompts:
            f.write(f"@prefix {prefix}\n")
            f.write(text.replace("\n", " ") + "\n")
    cap = workdir / f"{tag}.logits"
    env = ns.base_env(True, False, chunk, env_extra)
    env["STRATA_NC_ENABLE_LOGIT_CAPTURE"] = "1"
    env["STRATA_NC_LOGIT_CAPTURE_PATH"] = str(cap)
    cmd = [str(pathlib.Path(binary).resolve()), "--model", MODEL, "--gpus", "2", "--tp", "2",
           "--ctx", str(ctx), "--chunk", str(chunk), "--mtp", "0", "--cuda-graph", "0",
           "--cpu-threads", "32", "--kv", kv, "--reasoning", "low", "--temp", "0",
           "--teacher-force-file", str(pfile)]
    t0 = time.time()
    proc = subprocess.run(cmd, cwd=str(pathlib.Path(binary).resolve().parent), env=env,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                          errors="replace", timeout=timeout)
    wall = time.time() - t0
    (workdir / f"{tag}.err").write_text(proc.stderr, encoding="utf-8")
    if proc.returncode != 0:
        raise RuntimeError(f"capture {tag} rc={proc.returncode}: {proc.stderr[-2000:]}")
    seqs = {}
    for line in proc.stdout.splitlines():
        if line.startswith("PROMPT "):
            parts = line.split()
            idx = int(parts[1]); n = int(parts[2])
            ids = [int(x) for x in parts[3:]]
            if len(ids) != n:
                raise RuntimeError(f"bad PROMPT count {tag} {idx}: {n} vs {len(ids)}")
            seqs[idx] = ids
    total_line = [l for l in proc.stdout.splitlines() if l.startswith("TOTAL ")]
    total_pos = int(total_line[-1].split()[1]) if total_line else -1
    meta = {"tag": tag, "binary": str(pathlib.Path(binary).resolve()),
            "binary_sha256": ns.sha256(str(pathlib.Path(binary).resolve())),
            "kv": kv, "chunk": chunk, "ctx": ctx, "env_extra": env_extra,
            "effective_env": {k: v for k, v in sorted(env.items()) if k.startswith("STRATA_NC_")},
            "cap": str(cap), "total_pos": total_pos, "wall_s": round(wall, 3),
            "prompt_counts": [len(seqs[i]) for i in range(len(seqs))],
            "seqs": seqs, "stderr_tail": "\n".join(proc.stderr.splitlines()[-12:])}
    (workdir / f"{tag}.meta.json").write_text(json.dumps(meta, ensure_ascii=False) + "\n",
                                              encoding="utf-8")
    print(f"[capture {tag}] wall={wall:.1f}s positions={total_pos} seqs={meta['prompt_counts']}",
          flush=True)
    return meta


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workdir", type=pathlib.Path, default=pathlib.Path("/tmp/phase10-longctx-num"))
    ap.add_argument("--count-bin", default=COUNT_BIN)
    ap.add_argument("--ctx", type=int, default=32768)
    ap.add_argument("--chunk", type=int, default=4096)
    ap.add_argument("--timeout", type=int, default=1800)
    ap.add_argument("--capture-bin", default=None)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--kv", default="bf16", choices=("bf16", "q8_0"))
    ap.add_argument("--env", action="append", default=[])
    ap.add_argument("--compare-a", default=None)
    ap.add_argument("--compare-b", default=None)
    ap.add_argument("--report", type=pathlib.Path, default=None)
    a = ap.parse_args()
    a.workdir.mkdir(parents=True, exist_ok=True)
    prompts_meta = prepare_prompts(a.workdir, a.count_bin, a.ctx)
    if a.capture_bin:
        if not a.tag:
            ap.error("--tag is required with --capture-bin")
        extra = {}
        for item in a.env:
            k, v = item.split("=", 1)
            extra[k] = v
        capture(a.capture_bin, a.tag, a.workdir, a.kv, a.chunk, a.ctx, extra, prompts_meta, a.timeout)
    if a.compare_a and a.compare_b:
        def load(tag):
            meta = json.loads((a.workdir / f"{tag}.meta.json").read_text(encoding="utf-8"))
            seqs = {int(k): v for k, v in meta["seqs"].items()}
            return {"cap": pathlib.Path(meta["cap"]), "seqs": seqs, "total_pos": meta["total_pos"]}
        prompts = [(p["label"], p["text"], p["prefix"]) for p in prompts_meta]
        cmp = ns.compare_captures(load(a.compare_a), load(a.compare_b), prompts, "phase10")
        report_path = a.report or (a.workdir / f"compare_{a.compare_a}_vs_{a.compare_b}.json")
        info = {"a": a.compare_a, "b": a.compare_b, "context": a.ctx,
                "prompt_expected_tokens": [p["expected_total_tokens"] for p in prompts_meta],
                "prefixes": [p["prefix"] for p in prompts_meta], "comparison": cmp}
        report_path.write_text(json.dumps(info, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(json.dumps({"report": str(report_path), "total": cmp["total"]}, indent=2), flush=True)
    if not a.capture_bin and not (a.compare_a and a.compare_b):
        ap.error("provide --capture-bin/--tag or --compare-a/--compare-b")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
