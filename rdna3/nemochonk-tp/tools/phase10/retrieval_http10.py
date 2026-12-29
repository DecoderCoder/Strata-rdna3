#!/usr/bin/env python3
"""Phase 10 persistent HTTP retrieval matrix on the native Strata engine.

Uses one isolated model process and sequential strict completed-final-answer
checks across families, prompt lengths and fact placements.  Prompt builders
and fixed seeds are shared with the Phase 7 retrieval_suite.
"""
from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import os
import pathlib
import socket
import subprocess
import sys
import time

ROOT = "/home/decode/AI/strata-rdna3"
BUILD_REL = "build-nemochonk-phase-compact"
TOOLS7 = pathlib.Path(ROOT) / "src-nemochonk/rdna3/nemochonk-tp/tools/phase7"
sys.path.insert(0, str(TOOLS7))
import retrieval_suite as r7  # noqa: E402

FAMILIES = ("hamburg", "numeric_id", "key_value", "json", "source_code",
            "english", "russian", "sensor", "multi_fact", "distractor")
LENGTHS = (512, 1024, 2048, 4096, 8192, 16384, 24000, 32000)
PLACEMENTS = (5, 25, 50, 75, 95)


def free_port(preferred):
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        s.bind(("127.0.0.1", preferred))
    except OSError:
        s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def wait_ready(host, port, proc, timeout):
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited rc={proc.returncode}")
        try:
            c = http.client.HTTPConnection(host, port, timeout=0.5)
            c.request("GET", "/v1/models")
            r = c.getresponse(); r.read(); c.close()
            if r.status == 200:
                return time.perf_counter() - t0
        except OSError:
            pass
        time.sleep(0.05)
    raise TimeoutError("server ready timeout")


def request_stream(host, port, prompt, question, expected, max_tokens, reasoning, timeout):
    payload = {
        "model": "nemochonk",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens, "temperature": 0.0, "top_p": 1.0,
        "stream": True, "reasoning_effort": reasoning,
    }
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    c = http.client.HTTPConnection(host, port, timeout=timeout)
    t0 = time.perf_counter()
    c.request("POST", "/v1/chat/completions", body=body,
              headers={"Content-Type": "application/json", "Accept": "text/event-stream"})
    r = c.getresponse()
    t_headers = time.perf_counter() - t0
    if r.status != 200:
        raw = r.read().decode("utf-8", "replace")
        c.close()
        return {"http_status": r.status, "error": raw[:1000], "done": False}
    reasoning_text = ""
    content_text = ""
    first_token_s = None
    finish_reason = None
    usage = {}
    timings = {}
    done = False
    while True:
        line = r.readline()
        if not line:
            break
        if not line.startswith(b"data: "):
            continue
        data = line[6:].strip()
        if data == b"[DONE]":
            done = True
            break
        obj = json.loads(data)
        if obj.get("usage"):
            usage = obj["usage"]
        if obj.get("timings"):
            timings = obj["timings"]
        choices = obj.get("choices") or []
        if not choices:
            continue
        ch = choices[0]
        if ch.get("finish_reason") is not None:
            finish_reason = ch["finish_reason"]
        d = ch.get("delta") or {}
        rc = d.get("reasoning_content")
        cc = d.get("content")
        if (rc or cc) and first_token_s is None:
            first_token_s = time.perf_counter() - t0
        if rc:
            reasoning_text += rc
        if cc:
            content_text += cc
    total_s = time.perf_counter() - t0
    c.close()
    final_norm = content_text.strip().strip('"\'`').strip()
    completed = bool(done and finish_reason == "stop" and final_norm)
    strict = bool(completed and final_norm == expected)
    numeric = expected.isdigit()
    invalid = bool(completed and numeric and final_norm and
                   not __import__("re").fullmatch(r"\d+", final_norm))
    qtail = question.strip()
    echo = bool(qtail and (qtail in content_text or (final_norm.startswith("What ") and "Hamburg" in final_norm)))
    return {
        "http_status": r.status, "done": done, "finish_reason": finish_reason,
        "headers_ms": round(t_headers * 1000.0, 3),
        "ttft_ms": round(first_token_s * 1000.0, 3) if first_token_s is not None else None,
        "total_ms": round(total_s * 1000.0, 3),
        "usage": usage, "timings": timings,
        "final_answer": final_norm[:160], "content_chars": len(content_text),
        "reasoning_chars": len(reasoning_text),
        "completed_final_answer": completed, "strict_final_exact_match": strict,
        "reasoning_present": len(reasoning_text) > 0,
        "prompt_echo": echo, "invalid_output": invalid,
        "empty_output": len(final_norm) == 0,
        "answer_present": expected in (reasoning_text + content_text),
        "answer_present_in_reasoning": expected in reasoning_text,
    }


def select_cases(args):
    fams = list(FAMILIES) if args.families == "all" else [x.strip() for x in args.families.split(",") if x.strip()]
    lengths = [int(x) for x in args.lengths.split(",") if x.strip()]
    if args.staged:
        return [("numeric_id", 512, 25), ("numeric_id", 2048, 50), ("numeric_id", 4096, 5),
                ("key_value", 4096, 50), ("json", 8192, 75), ("source_code", 4096, 95),
                ("english", 8192, 50), ("russian", 4096, 50), ("sensor", 8192, 5),
                ("multi_fact", 8192, 95), ("distractor", 4096, 50), ("hamburg", 24287, 50)]
    cases = []
    if args.matrix in ("broad", "both"):
        for li, length in enumerate(lengths):
            for fi, fam in enumerate(fams):
                if fam == "hamburg":
                    cases.append((fam, 24287, 50))
                    continue
                placement = PLACEMENTS[(li * 2 + fi) % len(PLACEMENTS)]
                cases.append((fam, length, placement))
    if args.matrix in ("placements", "both"):
        for fam in fams:
            if fam == "hamburg":
                continue
            for placement in PLACEMENTS:
                c = (fam, args.placement_length, placement)
                if c not in cases:
                    cases.append(c)
    # de-duplicate while preserving deterministic order
    seen, out = set(), []
    for c in cases:
        if c not in seen:
            seen.add(c)
            out.append(c)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default=f"{ROOT}/{BUILD_REL}/strata-nemochonk-pr")
    ap.add_argument("--model", default=r7.DEFAULT_MODEL)
    ap.add_argument("--profile", default="C", choices=("A", "C"))
    ap.add_argument("--kv", default="bf16", choices=("bf16", "q8_0", "q4_0"))
    ap.add_argument("--out-dir", default=f"{ROOT}/{BUILD_REL}/results-opt/phase10/retrieval_http")
    ap.add_argument("--tag", default="run")
    ap.add_argument("--matrix", default="broad", choices=("broad", "placements", "both", "staged"))
    ap.add_argument("--staged", action="store_true")
    ap.add_argument("--families", default="all")
    ap.add_argument("--lengths", default="512,1024,2048,4096,8192,16384,24000,32000")
    ap.add_argument("--placement-length", type=int, default=4096)
    ap.add_argument("--gen", type=int, default=256)
    ap.add_argument("--ctx", type=int, default=32768)
    ap.add_argument("--chunk", type=int, default=8192)
    ap.add_argument("--spill", type=int, default=46)
    ap.add_argument("--stage", type=int, default=16)
    ap.add_argument("--reasoning", default="high")
    ap.add_argument("--port", type=int, default=18092)
    ap.add_argument("--timeout", type=float, default=600.0)
    ap.add_argument("--load-timeout", type=float, default=180.0)
    ap.add_argument("--max-cases", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--env", action="append", default=[])
    a = ap.parse_args()
    out = pathlib.Path(a.out_dir) / a.tag
    out.mkdir(parents=True, exist_ok=True)
    cases = select_cases(a)
    if a.max_cases > 0:
        cases = cases[:a.max_cases]
    records = []
    if a.resume and (out / "results.json").exists():
        try:
            records = json.loads((out / "results.json").read_text(encoding="utf-8")).get("records", [])
        except Exception:
            records = []
    done_tags = {r["tag"] for r in records if r.get("strict_final_exact_match")}
    port = free_port(a.port)
    env = {k: v for k, v in os.environ.items() if not k.startswith("STRATA_NC_")}
    env.update({
        "LD_LIBRARY_PATH": "/opt/rocm/core-10.2/lib:/opt/rocm/lib",
        "HIP_VISIBLE_DEVICES": "0,1", "GPU_MAX_HW_QUEUES": "8", "STRATA_NO_ARENA_THP": "1",
        "STRATA_NC_ENABLE_SPILL_STATS": "0", "STRATA_NC_Q4_WMMA_DECODE": "0",
        "STRATA_NC_TP_SPILL": str(a.spill), "STRATA_NC_TP_SPILL_STAGE": str(a.stage),
        "STRATA_NC_SPILL_DECODE_RING": "1", "STRATA_NC_TP_PHASE_RESIDENT": "1",
        "STRATA_NC_TP_PHASE_POLICY": "krater", "STRATA_NC_TP_FAST_RELOAD": "1",
        "STRATA_NC_GPU_PLAN": "1",
    })
    for item in a.env:
        if "=" not in item:
            ap.error(f"--env expects KEY=VALUE: {item}")
        k, v = item.split("=", 1)
        env[k] = v
    eprof = pathlib.Path(ROOT) / "src-nemochonk/rdna3/nemochonk-tp/tools/nemochonk.eprof.mixed"
    cmd = [str(pathlib.Path(a.bin).resolve()), "--model", a.model,
           "--host", "127.0.0.1", "--port", str(port), "--served-model-name", "nemochonk",
           "--gpus", "2", "--tp", "2", "--ctx", str(a.ctx), "--chunk", str(a.chunk),
           "--mtp", "0", "--cuda-graph", "0", "--cpu-threads", "32", "--kv", a.kv,
           "--reasoning", a.reasoning, "--temp", "0", "--top-p", "1.0", "--seed", "42",
           "--profile", a.profile]
    if eprof.exists():
        cmd += ["--expert-profile", str(eprof)]
    meta = {"case_count": len(cases), "cases": cases, "cmd": cmd,
            "effective_env": {k: v for k, v in sorted(env.items()) if k.startswith("STRATA_NC_")},
            "binary_sha256": r7.hashlib.sha256(pathlib.Path(a.bin).read_bytes()).hexdigest()
            if hasattr(r7, "hashlib") else hashlib.sha256(pathlib.Path(a.bin).read_bytes()).hexdigest()}
    fo = (out / "server.out").open("wb")
    fe = (out / "server.err").open("wb")
    proc = subprocess.Popen(cmd, cwd=str(pathlib.Path(a.bin).resolve().parent), env=env,
                            stdout=fo, stderr=fe)
    try:
        meta["server_ready_s"] = round(wait_ready("127.0.0.1", port, proc, a.load_timeout), 3)
        for idx, (fam, length, placement) in enumerate(cases):
            prompt, expected, question = r7.make_case(fam, length, placement)
            tag = f"{idx:03d}_{fam}_L{length}_P{placement}"
            rec = {"tag": tag, "family": fam, "length": length, "placement": placement,
                   "expected": expected, "question": question,
                   "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
                   "prompt_chars": len(prompt)}
            if tag in done_tags:
                rec["resumed"] = True
                records.append(rec)
                continue
            t0 = time.perf_counter()
            try:
                rec.update(request_stream("127.0.0.1", port, prompt, question, expected,
                                          a.gen, a.reasoning, a.timeout))
            except Exception as e:
                rec.update({"error": repr(e), "done": False, "strict_final_exact_match": False})
            rec["wall_s"] = round(time.perf_counter() - t0, 3)
            records.append(rec)
            print(f"[{idx+1}/{len(cases)}] {tag} exact={rec.get('strict_final_exact_match')} "
                  f"final={rec.get('final_answer')!r} ttft_ms={rec.get('ttft_ms')} "
                  f"finish={rec.get('finish_reason')} tokens={rec.get('usage', {}).get('completion_tokens')} "
                  f"wall={rec['wall_s']}s", flush=True)
            (out / "results.json").write_text(json.dumps(
                {"meta": meta, "records": records}, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill(); proc.wait(timeout=10)
        fo.close(); fe.close()
    valid = [r for r in records if not r.get("resumed")]
    summary = {
        "cases": len(records),
        "strict_exact": sum(bool(r.get("strict_final_exact_match")) for r in records),
        "completed_final": sum(bool(r.get("completed_final_answer")) for r in records),
        "reasoning_present": sum(bool(r.get("reasoning_present")) for r in records),
        "invalid": sum(bool(r.get("invalid_output")) for r in records),
        "empty": sum(bool(r.get("empty_output")) for r in records),
        "prompt_echo": sum(bool(r.get("prompt_echo")) for r in records),
        "truncated_length": sum(r.get("finish_reason") == "length" for r in records),
    }
    (out / "results.json").write_text(json.dumps(
        {"meta": meta, "summary": summary, "records": records}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return 0 if summary["strict_exact"] == len(records) else 1


if __name__ == "__main__":
    raise SystemExit(main())
