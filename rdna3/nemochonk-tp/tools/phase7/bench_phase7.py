#!/usr/bin/env python3
"""Phase 7/8 alternating A/B and attribution benchmark on the frozen Hamburg prompt.

Strict verification requires the expected answer in the completed final response
(after ``[/THINK]``), never merely anywhere in stdout or inside reasoning.  All
runtime knobs that affect the result (chunk, spill, stage, reasoning effort and
WMMA attention) are explicit CLI options and recorded in ``results.json``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = "/home/decode/AI/strata-rdna3"
BUILD_REL = "build-nemochonk-phase-compact"
MODEL = "/home/decode/AI/models/NemoChonk-Nano-95B-A7B-Preview-Uncensored-GGUF/MXFP4_MOE"
FIXTURE_REL = "src-nemochonk/rdna3/nemochonk-tp/tools/fixtures/krater/prompts/hamburg_prompt.txt"
PROFILE_REL = "src-nemochonk/rdna3/nemochonk-tp/tools/nemochonk.eprof.mixed"
EXPECTED_ANSWER = "34236"
BASE_ENV = {
    "LD_LIBRARY_PATH": "/opt/rocm/core-10.2/lib:/opt/rocm/lib",
    "HIP_VISIBLE_DEVICES": "0,1", "GPU_MAX_HW_QUEUES": "8", "STRATA_NO_ARENA_THP": "1",
    "STRATA_NC_DENSE_Q8": "1", "STRATA_NC_DENSE_Q4": "1", "STRATA_NC_PROGRESS": "0",
    "STRATA_NC_Q4_WMMA_DECODE": "0", "STRATA_NC_ENABLE_SPILL_STATS": "0",
    "STRATA_NC_TP_SPILL": "40", "STRATA_NC_TP_SPILL_STAGE": "12",
    "STRATA_NC_SPILL_DECODE_RING": "1", "STRATA_NC_TP_PHASE_RESIDENT": "1",
    "STRATA_NC_TP_PHASE_POLICY": "krater", "STRATA_NC_TP_FAST_RELOAD": "1",
    "STRATA_NC_GPU_PLAN": "1",
}
PP_RE = re.compile(r"\[nc\] pp: (\d+) tok in ([\d.]+)s \(([\d.]+) tok/s\) \| tg: (\d+) tok in ([\d.]+)s \(([\d.]+) tok/s\)")
PHASE_RE = re.compile(r"\[nc-tp\]\[phase\] prefill->decode resident: total_ms=([\d.]+)")
LOAD_RE = re.compile(r"\[nc\] Loaded TP=.*? in ([\d.]+)s.*?chunk=(\d+)")
THINK_OPEN = "[THINK]"
THINK_CLOSE = "[/THINK]"


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def normalize_final(text: str) -> str:
    return text.strip().strip("\"'`").strip()


def parse_output(stdout: str, stderr: str, expected: str, prompt: str,
                 question: str, gen_limit: int, rc: int, timed_out: bool) -> dict:
    """Separate completion/strict-final metrics from answer-anywhere matching.

    The high-reasoning model writes ``[THINK]...[/THINK]`` followed by its final
    answer.  A generation cap can stop the stream while still inside reasoning;
    in that case the expected number may occur in stdout yet there is no
    completed final response.  Strict matching therefore requires the closing
    tag (or a response that never opened a thinking section) and a final text
    section equal to the expected answer.
    """
    text = stdout.replace("\r\n", "\n")
    m_pp = PP_RE.search(stderr)
    gen_tokens = int(m_pp.group(4)) if m_pp else None
    has_open = THINK_OPEN in text
    close_pos = text.rfind(THINK_CLOSE)
    has_close = close_pos >= 0
    if has_close:
        reasoning_text = text[:close_pos]
        final_text = text[close_pos + len(THINK_CLOSE):]
        reasoning_completed = True
    elif has_open:
        reasoning_text = text.split(THINK_OPEN, 1)[1]
        final_text = ""
        reasoning_completed = False
    else:
        reasoning_text = ""
        final_text = text
        reasoning_completed = True
    final_norm = normalize_final(final_text)
    answer_present_anywhere = expected in text
    answer_present_in_reasoning = expected in reasoning_text
    completed_final_answer = bool(rc == 0 and not timed_out and reasoning_completed and final_norm)
    strict_final_exact_match = bool(completed_final_answer and final_norm == expected)
    numeric_expected = expected.isdigit()
    invalid_output = bool(completed_final_answer and numeric_expected
                          and not re.fullmatch(r"\d+", final_norm))
    hit_generation_limit = bool(gen_tokens is not None and gen_tokens >= gen_limit)
    output_truncated_by_generation_limit = bool(hit_generation_limit or timed_out)
    prompt_lines = [ln.strip() for ln in prompt.strip().splitlines() if ln.strip()]
    prompt_tail = prompt_lines[-1] if prompt_lines else question.strip()
    qtail = question.strip()
    prompt_echo = bool((qtail and qtail in text) or (prompt_tail and prompt_tail in text)
                       or (final_norm.startswith("What ") and "Hamburg" in final_norm))
    return {
        "gen_tokens": gen_tokens,
        "answer_present_anywhere": answer_present_anywhere,
        "answer_present_in_reasoning": answer_present_in_reasoning,
        "completed_final_answer": completed_final_answer,
        "strict_final_exact_match": strict_final_exact_match,
        "reasoning_completed": reasoning_completed,
        "output_truncated_by_generation_limit": output_truncated_by_generation_limit,
        "hit_generation_limit": hit_generation_limit,
        "prompt_echo": prompt_echo,
        "invalid_output": invalid_output,
        "empty_output": len(final_norm) == 0,
        "final_answer": final_norm[:160],
    }


def run_once(tag: str, binary: str, extra_env: dict, prompt: str, out_dir: Path,
             args) -> dict:
    run_dir = out_dir / tag
    run_dir.mkdir(parents=True, exist_ok=True)
    env = {k: v for k, v in os.environ.items() if not k.startswith("STRATA_NC_")}
    env.update(BASE_ENV)
    env["STRATA_NC_TP_SPILL"] = str(args.spill)
    env["STRATA_NC_TP_SPILL_STAGE"] = str(args.stage)
    env.update(extra_env)
    # Always record the effective values, including any attribution default.
    env.setdefault("STRATA_NC_ATTN_WMMA", "0")
    question = "What is the storage code of Hamburg? Answer with the number only."
    cmd = [binary, "--model", MODEL, "--chat", prompt, "--gen", str(args.gen),
           "--gpus", "2", "--tp", "2", "--ctx", str(args.ctx), "--chunk", str(args.chunk),
           "--mtp", "0", "--cuda-graph", "0", "--cpu-threads", "32",
           "--reasoning", args.reasoning, "--temp", str(args.temp),
           "--top-p", str(args.top_p), "--seed", str(args.seed), "--kv", "bf16",
           "--expert-profile", os.path.join(ROOT, PROFILE_REL)]
    t0 = time.perf_counter()
    timed_out = False
    try:
        p = subprocess.run(cmd, cwd=str(Path(binary).parent), env=env,
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                           timeout=args.timeout)
        rc, out, err = p.returncode, p.stdout, p.stderr
    except subprocess.TimeoutExpired as e:
        timed_out = True
        rc, out, err = 124, e.stdout or b"", e.stderr or b""
    wall = time.perf_counter() - t0
    (run_dir / "run.out").write_bytes(out)
    (run_dir / "run.err").write_bytes(err)
    (run_dir / "command.json").write_text(json.dumps({
        "cmd": cmd, "env": env, "cwd": str(Path(binary).parent),
    }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    stdout = out.decode("utf-8", "replace")
    stderr = err.decode("utf-8", "replace")
    m = PP_RE.search(stderr)
    ml = LOAD_RE.search(stderr)
    mp = PHASE_RE.search(stderr)
    strict = parse_output(stdout, stderr, EXPECTED_ANSWER, prompt, question,
                          args.gen, rc, timed_out)
    rec = {
        "tag": tag, "binary": binary, "binary_sha256": sha256(binary),
        "extra_env": extra_env, "effective_env": {k: env[k] for k in sorted(env) if k.startswith("STRATA_NC_")},
        "rc": rc, "timed_out": timed_out,
        "wall_s": round(wall, 3), "load_s": float(ml.group(1)) if ml else None,
        "actual_chunk": int(ml.group(2)) if ml else None,
        "prompt_tokens": int(m.group(1)) if m else None,
        "prefill_s": float(m.group(2)) if m else None,
        "prefill_tps": float(m.group(3)) if m else None,
        "gen_tokens": strict["gen_tokens"],
        "decode_tps": float(m.group(6)) if m else None,
        "phase_transition_ms": float(mp.group(1)) if mp else None,
        **{k: v for k, v in strict.items() if k != "gen_tokens"},
        "output_bytes": len(stdout),
        "output_sha256": hashlib.sha256(stdout.encode()).hexdigest(),
    }
    print(json.dumps(rec, ensure_ascii=False), flush=True)
    return rec


def summary_for(records: list[dict], prefix: str, suffix: str) -> dict:
    sel = [r for r in records if r["tag"].startswith(prefix) and r["tag"].endswith(suffix)]
    pp = sorted(r["prefill_tps"] for r in sel if r["prefill_tps"] is not None)
    wall = sorted(r["wall_s"] for r in sel)
    return {
        "runs": len(sel),
        "median_prefill_tps": pp[len(pp) // 2] if pp else None,
        "median_wall_s": wall[len(wall) // 2] if wall else None,
        "strict_exact_count": sum(bool(r.get("strict_final_exact_match")) for r in sel),
        "completed_final_count": sum(bool(r.get("completed_final_answer")) for r in sel),
        "answer_anywhere_count": sum(bool(r.get("answer_present_anywhere")) for r in sel),
        "reasoning_completed_count": sum(bool(r.get("reasoning_completed")) for r in sel),
        "truncated_count": sum(bool(r.get("output_truncated_by_generation_limit")) for r in sel),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default=os.path.join(ROOT, BUILD_REL, "results-opt/phase8/reference/ref-phase7-c259-8ea57eb9"))
    ap.add_argument("--cand", default=os.path.join(ROOT, BUILD_REL, "strata-nemochonk-pr"))
    ap.add_argument("--out-dir", default=os.path.join(ROOT, BUILD_REL, "results-opt/phase8/bench"))
    ap.add_argument("--pairs", type=int, default=3)
    ap.add_argument("--attribution", action="store_true")
    ap.add_argument("--include-ref-b", action="store_true",
                    help="also run Reference B (frozen Phase 7 binary with WMMA attention on)")
    ap.add_argument("--gen", type=int, default=256)
    ap.add_argument("--ctx", type=int, default=32768)
    ap.add_argument("--chunk", type=int, default=4096)
    ap.add_argument("--spill", type=int, default=40)
    ap.add_argument("--stage", type=int, default=12)
    ap.add_argument("--reasoning", default="high")
    ap.add_argument("--temp", type=float, default=0.0)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--timeout", type=int, default=300)
    ap.add_argument("--wmma-attn", type=int, choices=(0, 1), default=1,
                    help="candidate STRATA_NC_ATTN_WMMA value (default 1)")
    ap.add_argument("--ref-wmma-attn", type=int, choices=(0, 1), default=0,
                    help="reference A=0 scalar (default), B=1 WMMA")
    ap.add_argument("--cand-env", action="append", default=[],
                    help="extra KEY=VALUE for candidate variants (repeatable)")
    ap.add_argument("--ref-env", action="append", default=[],
                    help="extra KEY=VALUE for reference variants (repeatable)")
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    prompt = (Path(ROOT) / FIXTURE_REL).read_text(encoding="utf-8")
    def parse_env(items):
        out = {}
        for item in items:
            if "=" not in item:
                ap.error(f"env override expects KEY=VALUE, got {item!r}")
            k, v = item.split("=", 1)
            out[k] = v
        return out
    cand_extra = parse_env(args.cand_env)
    ref_extra = parse_env(args.ref_env)
    variants = {
        "reference": (args.ref, {"STRATA_NC_ATTN_WMMA": str(args.ref_wmma_attn), **ref_extra}),
        "indexer_only": (args.cand, {"STRATA_NC_ATTN_WMMA": "0", "STRATA_NC_TOPK_KEEP_SORT": "1", **cand_extra}),
        "topk_only": (args.cand, {"STRATA_NC_ATTN_WMMA": "0", "STRATA_NC_IDX_REF": "1", **cand_extra}),
        "attention_only": (args.cand, {"STRATA_NC_ATTN_WMMA": "1", "STRATA_NC_IDX_REF": "1", "STRATA_NC_TOPK_KEEP_SORT": "1", **cand_extra}),
        "combined": (args.cand, {"STRATA_NC_ATTN_WMMA": str(args.wmma_attn), **cand_extra}),
    }
    if args.include_ref_b:
        variants["reference_wmma"] = (args.ref, {"STRATA_NC_ATTN_WMMA": "1", **ref_extra})
    records = []
    meta = {
        "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
        "expected_answer": EXPECTED_ANSWER,
        "ref_sha256": sha256(args.ref), "cand_sha256": sha256(args.cand),
        "config": vars(args), "base_env": BASE_ENV,
    }
    for p in range(1, args.pairs + 1):
        if args.include_ref_b:
            order = ["reference", "reference_wmma", "combined"] if (p % 2 == 1) else ["combined", "reference_wmma", "reference"]
        else:
            order = ["reference", "combined"] if (p % 2 == 1) else ["combined", "reference"]
        for which in order:
            binary, env = variants[which]
            rec = run_once(f"pair{p}_{which}", binary, env, prompt, out_dir, args)
            rec["pair"] = p
            records.append(rec)
    if args.attribution:
        for which in ("indexer_only", "topk_only", "attention_only"):
            binary, env = variants[which]
            rec = run_once(f"attrib_{which}", binary, env, prompt, out_dir, args)
            rec["pair"] = None
            records.append(rec)
    summary = {
        "meta": meta, "records": records,
        "reference": summary_for(records, "pair", "reference"),
        "combined": summary_for(records, "pair", "combined"),
    }
    if args.include_ref_b:
        summary["reference_wmma"] = summary_for(records, "pair", "reference_wmma")
    summary["all_strict_exact"] = all(bool(r.get("strict_final_exact_match")) for r in records)
    summary["all_reasoning_completed"] = all(bool(r.get("reasoning_completed")) for r in records)
    summary["any_truncated"] = any(bool(r.get("output_truncated_by_generation_limit")) for r in records)
    summary["any_timeout"] = any(bool(r.get("timed_out")) for r in records)
    (out_dir / "results.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    printable = {k: v for k, v in summary.items() if k != "records"}
    print(json.dumps(printable, indent=2, ensure_ascii=False), flush=True)
    ok = all(r["rc"] == 0 and r.get("strict_final_exact_match") for r in records)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
