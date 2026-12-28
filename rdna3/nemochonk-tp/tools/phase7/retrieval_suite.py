#!/usr/bin/env python3
"""Reproducible Phase 7 long-context retrieval suite for NemoChonk TP2.

Each case is generated deterministically from a fixed per-family seed, records
its raw UTF-8 prompt SHA-256 and exact engine token count, and runs one isolated
CLI process.  Metrics separate exact final-answer match from answer-present,
prompt echo, invalid/empty output and repetition.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import subprocess
import sys
import time
from pathlib import Path

DEFAULT_MODEL = "/home/decode/AI/models/NemoChonk-Nano-95B-A7B-Preview-Uncensored-GGUF/MXFP4_MOE"
DEFAULT_PROFILE_REL = "src-nemochonk/rdna3/nemochonk-tp/tools/nemochonk.eprof.mixed"
DEFAULT_BIN_REL = "build-nemochonk-phase-compact/strata-nemochonk-pr"
ROOT = "/home/decode/AI/strata-rdna3"
COMMON_ENV = {
    "LD_LIBRARY_PATH": "/opt/rocm/core-10.2/lib:/opt/rocm/lib",
    "HIP_VISIBLE_DEVICES": "0,1", "GPU_MAX_HW_QUEUES": "8", "STRATA_NO_ARENA_THP": "1",
    "STRATA_NC_DENSE_Q8": "1", "STRATA_NC_DENSE_Q4": "1", "STRATA_NC_PROGRESS": "0",
    "STRATA_NC_Q4_WMMA_DECODE": "0", "STRATA_NC_ENABLE_SPILL_STATS": "0",
    "STRATA_NC_TP_SPILL": "40", "STRATA_NC_TP_SPILL_STAGE": "12",
    "STRATA_NC_SPILL_DECODE_RING": "1", "STRATA_NC_TP_PHASE_RESIDENT": "1",
    "STRATA_NC_TP_PHASE_POLICY": "krater", "STRATA_NC_TP_FAST_RELOAD": "1",
    "STRATA_NC_GPU_PLAN": "1",
}
FAMILIES = ("hamburg", "numeric_id", "key_value", "json", "source_code",
            "english", "russian", "sensor", "multi_fact", "distractor")
PLACEMENTS = (5, 25, 50, 75, 95)
LENGTHS = (512, 1024, 2048, 4096, 8192, 16384, 24000, 32000)


def filler_units(family: str, seed: int):
    rng = random.Random(seed)
    if family in ("english", "key_value", "multi_fact", "distractor", "json"):
        names = ["amber", "basalt", "cedar", "delta", "ember", "fjord", "granite",
                 "harbor", "indigo", "juniper", "kelp", "lumen", "maple", "nimbus"]
        units = []
        for i in range(5000):
            n = names[(i * 7 + rng.randrange(len(names))) % len(names)]
            units.append(
                f"Archive record {i:05d}: warehouse {n}-{rng.randrange(100,999)} "
                f"checked batch {rng.randrange(1000,9999)} and stored status notes "
                f"for the regional ledger with routine audit counters "
                f"{rng.randrange(10,99)} and {rng.randrange(100,999)}.")
        return units
    if family == "russian":
        base = [
            "Сводка наблюдений: складская партия проверена, температурный журнал заполнен, "
            "показания датчиков сохранены в архив для последующей сверки.",
            "Отчёт дежурного инженера: линия работает штатно, давление в норме, "
            "плановый осмотр завершён, замечаний по оборудованию нет.",
            "Техническая запись: маршрут доставки согласован, накладная подписана, "
            "контрольный номер внесён в таблицу и передан ответственному оператору.",
        ]
        return [base[i % 3] + f" Запись {i:05d}, период {rng.randrange(10,99)}." for i in range(5000)]
    if family == "source_code":
        units = []
        for i in range(5000):
            units.append(
                f"static int route_batch_{i:05d}(int slot, int flags) {{\n"
                f"    const int base = {rng.randrange(100,999)};\n"
                f"    return (slot * {rng.randrange(3,29)} + base) ^ flags;\n}}")
        return units
    if family == "sensor":
        units = []
        for i in range(5000):
            units.append(
                f"sensor_id=S{i%97:03d} ts=2026-12-28T{rng.randrange(10,23):02d}:"
                f"{rng.randrange(60):02d}:{rng.randrange(60):02d} temp_c="
                f"{rng.uniform(18,29):.2f} pressure_kpa={rng.uniform(98,104):.2f} "
                f"status=nominal sequence={i:05d}")
        return units
    return [f"Filler paragraph {i}: routine text used to separate facts in a long document." for i in range(5000)]


def make_case(family: str, length: int, placement: int, seed: int = 20261228):
    fam_seed = sum((i + 1) * ord(c) for i, c in enumerate(family)) % 100000
    rng = random.Random(seed + fam_seed)
    if family == "hamburg":
        p = Path(ROOT) / "src-nemochonk/rdna3/nemochonk-tp/tools/fixtures/krater/prompts/hamburg_prompt.txt"
        prompt = p.read_text(encoding="utf-8")
        return prompt, "34236", "What is the storage code of Hamburg? Answer with the number only."

    if family == "russian":
        approx_chars = int(length * 2.6)
    else:
        approx_chars = int(length * 3.6)
    units = filler_units(family, seed + length + placement)
    if family == "key_value":
        answer = f"{rng.randrange(10000,99999)}"
        fact = f"The storage code of Hamburg is {answer}. Internal key: hamburg.storage.code."
        question = "What is the storage code of Hamburg? Answer with the number only."
    elif family == "json":
        answer = f"{rng.randrange(10000,99999)}"
        fact = ('{"site": "Hamburg", "storage": {"code": "'
                + answer + '", "zone": "warehouse-west"}, "active": true}')
        question = "Read the JSON record. What is the storage code of Hamburg? Answer with the number only."
    elif family == "numeric_id":
        answer = f"{rng.randrange(10000,99999)}"
        fact = f"Verified note: the Hamburg storage code is {answer}."
        question = "What is the Hamburg storage code? Answer with the number only."
    elif family == "source_code":
        answer = f"{rng.randrange(10000,99999)}"
        fact = f"// The storage code of Hamburg is {answer}.\nint storage_code_hamburg() {{ return {answer}; }}"
        question = "What is the storage code of Hamburg? Answer with the number only."
    elif family in ("english", "distractor", "multi_fact"):
        answer = f"{rng.randrange(10000,99999)}"
        fact = f"The official Hamburg storage code is {answer}."
        if family == "distractor":
            decoys = [f"The branch office code in Bremen is {rng.randrange(10000,99999)}.",
                      f"The archival reference for Munich is {rng.randrange(10000,99999)}."]
            fact = " ".join(decoys) + " " + fact
        if family == "multi_fact":
            others = [f"The warehouse {k} access code is {rng.randrange(10000,99999)}." for k in ("Alpha", "Beta", "Gamma")]
            fact = " ".join(others) + " " + fact
        question = "What is the official Hamburg storage code? Answer with the number only."
    elif family == "russian":
        answer = f"{rng.randrange(10000,99999)}"
        fact = f"Проверенная запись: код хранения Гамбурга равен {answer}."
        question = "Каков код хранения Гамбурга? Ответь только числом."
    elif family == "sensor":
        answer = f"{rng.randrange(10000,99999)}"
        fact = (f"sensor_id=S077 ts=2026-12-28T12:00:00 target_line=Hamburg "
                f"storage_code={answer} status=verified")
        question = "Which storage_code belongs to Hamburg in the S077 sensor record? Answer with the number only."
    else:
        raise ValueError(f"unknown family {family}")

    # Build filler until the requested approximate character budget, then split
    # at the requested placement and insert the fact once.
    parts, total = [], 0
    for u in units:
        parts.append(u + "\n")
        total += len(u) + 1
        if total >= approx_chars:
            break
    text = "".join(parts)
    # Prefer cutting at a line boundary.
    cut = int(len(text) * placement / 100.0)
    nl = text.find("\n", cut)
    if nl >= 0:
        cut = nl + 1
    if family == "source_code":
        prompt = ("Run 0.731. Read this source excerpt and answer the question.\n"
                  + text[:cut] + "\n" + fact + "\n" + text[cut:] + "\n" + question)
    elif family == "json":
        prompt = ("Read the archive and the embedded JSON record carefully.\n"
                  + text[:cut] + "\n" + fact + "\n" + text[cut:] + "\n" + question)
    else:
        prompt = ("Read the document and find the requested Hamburg fact.\n"
                  + text[:cut] + "\n" + fact + "\n" + text[cut:] + "\n" + question)
    return prompt, answer, question


def parse_metrics(stdout: str, stderr: str, expected: str, question: str,
                  gen_limit: int | None = None, rc: int = 0,
                  timed_out: bool = False):
    text = stdout.replace("\r\n", "\n")
    has_open = "[THINK]" in text
    close_pos = text.rfind("[/THINK]")
    has_close = close_pos >= 0
    if has_close:
        reasoning_text = text[:close_pos]
        final = text[close_pos + len("[/THINK]"):]
    elif has_open:
        reasoning_text = text.split("[THINK]", 1)[1]
        final = ""
    else:
        reasoning_text = ""
        final = text
    final_norm = final.strip().strip('"\'`').strip()
    words = re.findall(r"\S+", text)
    unique = len(set(words))
    repeat_ratio = (1.0 - unique / len(words)) if words else 0.0
    numeric_expected = expected.isdigit()
    m_tok = re.search(r"Prompt tokens \((\d+)\)", stderr)
    m_pp = re.search(r"\[nc\] pp: (\d+) tok in ([\d.]+)s \(([\d.]+) tok/s\) \| tg: (\d+) tok in [\d.]+s", stderr)
    m_chunk = re.search(r"chunk=(\d+)", stderr)
    generated_tokens = int(m_pp.group(4)) if m_pp else None
    reasoning_completed = bool(has_close or not has_open)
    hit_limit = bool(gen_limit is not None and generated_tokens is not None
                     and generated_tokens >= gen_limit)
    completed_final_answer = bool(rc == 0 and not timed_out and reasoning_completed and final_norm)
    strict_exact = bool(completed_final_answer and final_norm == expected)
    invalid = bool(completed_final_answer and numeric_expected and final_norm
                   and not re.fullmatch(r"\d+", final_norm))
    qtail = question.strip()
    echo = qtail in text or (final_norm.startswith("What ") and "Hamburg" in final_norm)
    return {
        "final_answer": final_norm[:160],
        "exact_match": strict_exact,
        "strict_final_exact_match": strict_exact,
        "answer_present": expected in text,
        "answer_present_anywhere": expected in text,
        "answer_present_in_reasoning": expected in reasoning_text,
        "completed_final_answer": completed_final_answer,
        "reasoning_completed": reasoning_completed,
        "output_truncated_by_generation_limit": bool(hit_limit or timed_out),
        "hit_generation_limit": hit_limit,
        "prompt_echo": bool(echo),
        "invalid_output": bool(invalid),
        "empty_output": len(final_norm) == 0,
        "repeat_ratio": round(repeat_ratio, 4),
        "generated_tokens": generated_tokens,
        "prompt_tokens_engine": int(m_tok.group(1)) if m_tok else None,
        "prefill_s": float(m_pp.group(2)) if m_pp else None,
        "prefill_tps": float(m_pp.group(3)) if m_pp else None,
        "actual_chunk": int(m_chunk.group(1)) if m_chunk else None,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default=os.path.join(ROOT, DEFAULT_BIN_REL))
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--profile", default=os.path.join(ROOT, DEFAULT_PROFILE_REL))
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "build-nemochonk-phase-compact/results-opt/phase7/retrieval"))
    ap.add_argument("--families", default="numeric_id,key_value,json,source_code,english,russian,sensor,multi_fact,distractor")
    ap.add_argument("--lengths", default="512,2048,8192,24000")
    ap.add_argument("--placements", default="5,50,95")
    ap.add_argument("--gen", type=int, default=128)
    ap.add_argument("--ctx", type=int, default=32768)
    ap.add_argument("--chunk", type=int, default=4096)
    ap.add_argument("--reasoning", default="high")
    ap.add_argument("--temp", type=float, default=0.0)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--timeout", type=int, default=300)
    ap.add_argument("--staged", action="store_true",
                    help="Run a compact fixed representative set (12 cases) instead of the full matrix.")
    ap.add_argument("--env", action="append", default=[], help="extra KEY=VALUE env")
    ap.add_argument("--max-cases", type=int, default=0)
    ap.add_argument("--resume", action="store_true", help="Keep successful records already in out-dir/results.json.")
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.staged:
        cases = [
            ("numeric_id", 512, 25), ("numeric_id", 2048, 50), ("numeric_id", 4096, 5),
            ("key_value", 4096, 50), ("json", 8192, 75), ("source_code", 4096, 95),
            ("english", 8192, 50), ("russian", 4096, 50), ("sensor", 8192, 5),
            ("multi_fact", 8192, 95), ("distractor", 4096, 50), ("hamburg", 24287, 50),
        ]
    else:
        families = [x.strip() for x in args.families.split(",") if x.strip()]
        lengths = [int(x) for x in args.lengths.split(",") if x.strip()]
        placements = [int(x) for x in args.placements.split(",") if x.strip()]
        cases = [(f, l, p) for l in lengths for p in placements for f in families]
    if args.max_cases > 0:
        cases = cases[:args.max_cases]

    env = {k: v for k, v in os.environ.items() if not k.startswith("STRATA_NC_")}
    env.update(COMMON_ENV)
    for item in args.env:
        if "=" not in item:
            ap.error(f"--env expects KEY=VALUE, got {item!r}")
        k, v = item.split("=", 1)
        env[k] = v
    existing = {}
    if args.resume and (out_dir / "results.json").exists():
        try:
            for rec in json.loads((out_dir / "results.json").read_text(encoding="utf-8")):
                existing[rec.get("tag")] = rec
        except Exception:
            existing = {}
    results, transcript = [], []
    for idx, (family, length, placement) in enumerate(cases):
        prompt, expected, question = make_case(family, length, placement)
        sha = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        tag = f"{idx:03d}_{family}_L{length}_P{placement}"
        if tag in existing and existing[tag].get("rc") == 0 and not existing[tag].get("timed_out") \
                and existing[tag].get("strict_final_exact_match", existing[tag].get("exact_match")):
            r = existing[tag]
            results.append(r)
            transcript.append(f"[{tag}] rc={r['rc']} exact={r['exact_match']} present={r['answer_present']} "
                              f"echo={r['prompt_echo']} tok={r['prompt_tokens_engine']} "
                              f"pp={r['prefill_tps']} final={r['final_answer']!r}")
            print(transcript[-1], flush=True)
            continue
        case_dir = out_dir / tag
        case_dir.mkdir(parents=True, exist_ok=True)
        cmd = [args.bin, "--model", args.model, "--chat", prompt,
               "--gen", str(args.gen), "--gpus", "2", "--tp", "2",
               "--ctx", str(args.ctx), "--chunk", str(args.chunk),
               "--mtp", "0", "--cuda-graph", "0", "--cpu-threads", "32",
               "--reasoning", args.reasoning, "--temp", str(args.temp),
               "--top-p", str(args.top_p), "--seed", str(args.seed), "--kv", "bf16"]
        if Path(args.profile).exists():
            cmd += ["--expert-profile", args.profile]
        t0 = time.time()
        timed_out = False
        try:
            p = subprocess.run(cmd, env=env, cwd=str(Path(args.bin).parent),
                               capture_output=True, timeout=args.timeout)
            rc, out, err = p.returncode, p.stdout, p.stderr
        except subprocess.TimeoutExpired as e:
            timed_out = True
            rc = 124
            out = e.stdout or b""
            err = e.stderr or b""
        wall = time.time() - t0
        (case_dir / "run.out").write_bytes(out)
        (case_dir / "run.err").write_bytes(err)
        stdout = out.decode("utf-8", "replace")
        stderr = err.decode("utf-8", "replace")
        met = parse_metrics(stdout, stderr, expected, question,
                            gen_limit=args.gen, rc=rc, timed_out=timed_out)
        rec = {
            "tag": tag, "family": family, "target_length": length,
            "placement_pct": placement, "prompt_sha256": sha,
            "prompt_chars": len(prompt), "expected_answer": expected,
            "rc": rc, "timed_out": timed_out, "wall_s": round(wall, 3),
            **met,
        }
        results.append(rec)
        transcript.append(f"[{tag}] rc={rc} strict={met['strict_final_exact_match']} "
                          f"present={met['answer_present_anywhere']} reasoning_complete={met['reasoning_completed']} "
                          f"truncated={met['output_truncated_by_generation_limit']} echo={met['prompt_echo']} "
                          f"tok={met['prompt_tokens_engine']} pp={met['prefill_tps']} final={met['final_answer']!r}")
        (out_dir / "results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(transcript[-1], flush=True)
    n = max(1, len(results))
    summary = {
        "cases": len(results),
        "exact_match_rate": sum(r.get("strict_final_exact_match", r.get("exact_match", False)) for r in results) / n,
        "strict_final_exact_match_rate": sum(r.get("strict_final_exact_match", r.get("exact_match", False)) for r in results) / n,
        "completed_final_answer_rate": sum(r.get("completed_final_answer", False) for r in results) / n,
        "reasoning_completed_rate": sum(r.get("reasoning_completed", False) for r in results) / n,
        "truncated_by_generation_limit_rate": sum(r.get("output_truncated_by_generation_limit", False) for r in results) / n,
        "answer_present_rate": sum(r.get("answer_present_anywhere", r.get("answer_present", False)) for r in results) / n,
        "answer_present_in_reasoning_rate": sum(r.get("answer_present_in_reasoning", False) for r in results) / n,
        "prompt_echo_rate": sum(r["prompt_echo"] for r in results) / n,
        "invalid_output_rate": sum(r["invalid_output"] for r in results) / n,
        "empty_output_rate": sum(r["empty_output"] for r in results) / n,
        "mean_repeat_ratio": sum(r["repeat_ratio"] or 0.0 for r in results) / n,
        "timeouts": sum(bool(r["timed_out"]) for r in results),
        "config": vars(args),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (out_dir / "transcript.txt").write_text("\n".join(transcript) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    return 0 if summary["timeouts"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
