#!/usr/bin/env python3
"""Phase 10 client-observed HTTP/SSE TTFT and inter-token latency benchmark.

Starts an isolated native Strata server on 127.0.0.1, waits for /v1/models,
then measures each streaming /v1/chat/completions request from the client's
clock: HTTP headers, first role chunk (after prefill), first real token
(content/reasoning_content), token event intervals, and total request time.
The server log is kept separately; production services are not touched.
"""
from __future__ import annotations

import argparse
import http.client
import json
import os
import pathlib
import socket
import subprocess
import time

ROOT = "/home/decode/AI/strata-rdna3"
BUILD_REL = "build-nemochonk-phase-compact"
MODEL = "/home/decode/AI/models/NemoChonk-Nano-95B-A7B-Preview-Uncensored-GGUF/MXFP4_MOE"
DEFAULT_PROMPT = "Say hello in one short sentence."


def free_port(preferred: int) -> int:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        s.bind(("127.0.0.1", preferred))
    except OSError:
        s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def percentile(vals, p):
    if not vals:
        return 0.0
    a = sorted(vals)
    if p <= 0:
        return a[0]
    if p >= 1:
        return a[-1]
    pos = p * (len(a) - 1)
    lo = int(pos)
    hi = min(len(a) - 1, lo + 1)
    return a[lo] * (1 - (pos - lo)) + a[hi] * (pos - lo)


def wait_ready(host: str, port: int, proc: subprocess.Popen, timeout: float) -> float:
    t0 = time.perf_counter()
    deadline = t0 + timeout
    while time.perf_counter() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited during load rc={proc.returncode}")
        try:
            c = http.client.HTTPConnection(host, port, timeout=0.5)
            c.request("GET", "/v1/models")
            r = c.getresponse()
            r.read()
            c.close()
            if r.status == 200:
                return time.perf_counter() - t0
        except OSError:
            pass
        time.sleep(0.05)
    raise TimeoutError("server did not become ready")


def request_stream(host: str, port: int, payload: dict, timeout: float) -> dict:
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
        return {"error": raw, "status": r.status, "headers_ms": t_headers * 1000.0}
    token_times = []
    t_role = None
    text = ""
    role = None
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
        choices = obj.get("choices") or []
        if not choices:
            continue
        d = choices[0].get("delta") or {}
        now = time.perf_counter()
        if d.get("role") and t_role is None:
            role = d["role"]
            t_role = now - t0
        piece = d.get("reasoning_content")
        if piece is None:
            piece = d.get("content")
        if piece:
            token_times.append(now - t0)
            text += piece
    t_total = time.perf_counter() - t0
    c.close()
    intervals_ms = [(token_times[i] - token_times[i - 1]) * 1000.0
                    for i in range(1, len(token_times))]
    rec = {
        "status": r.status,
        "headers_ms": t_headers * 1000.0,
        "role_ms": (t_role * 1000.0) if t_role is not None else None,
        "ttft_ms": token_times[0] * 1000.0 if token_times else None,
        "total_ms": t_total * 1000.0,
        "token_events": len(token_times),
        "done": done,
        "itl_p50_ms": percentile(intervals_ms, 0.50),
        "itl_p95_ms": percentile(intervals_ms, 0.95),
        "itl_p99_ms": percentile(intervals_ms, 0.99),
        "itl_min_ms": min(intervals_ms) if intervals_ms else 0.0,
        "itl_max_ms": max(intervals_ms) if intervals_ms else 0.0,
        "output_chars": len(text),
        "output_text_tail": text[-200:],
    }
    if token_times:
        rec["token_arrival_s"] = [round(v - token_times[0], 6) for v in token_times]
    return rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="client_ttft")
    ap.add_argument("--out-dir", default=f"{ROOT}/{BUILD_REL}/results-opt/phase10/client_ttft")
    ap.add_argument("--bin", default=f"{ROOT}/{BUILD_REL}/strata-nemochonk-pr")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--profile", default="C", choices=("A", "C"))
    ap.add_argument("--kv", default="bf16", choices=("bf16", "q8_0", "q4_0"))
    ap.add_argument("--prompt-file", default="")
    ap.add_argument("--chat", default=DEFAULT_PROMPT)
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--reasoning", default="low")
    ap.add_argument("--ctx", type=int, default=32768)
    ap.add_argument("--chunk", type=int, default=8192)
    ap.add_argument("--spill", type=int, default=46)
    ap.add_argument("--stage", type=int, default=16)
    ap.add_argument("--requests", type=int, default=1)
    ap.add_argument("--port", type=int, default=18091)
    ap.add_argument("--load-timeout", type=float, default=180.0)
    ap.add_argument("--request-timeout", type=float, default=600.0)
    ap.add_argument("--env", action="append", default=[])
    a = ap.parse_args()
    out = pathlib.Path(a.out_dir) / a.tag
    out.mkdir(parents=True, exist_ok=True)
    prompt = pathlib.Path(a.prompt_file).read_text(encoding="utf-8") if a.prompt_file else a.chat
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
    cmd = [str(pathlib.Path(a.bin).resolve()), "--model", a.model,
           "--host", "127.0.0.1", "--port", str(port), "--served-model-name", "nemochonk",
           "--gpus", "2", "--tp", "2", "--ctx", str(a.ctx), "--chunk", str(a.chunk),
           "--mtp", "0", "--cuda-graph", "0", "--cpu-threads", "32", "--kv", a.kv,
           "--reasoning", a.reasoning, "--temp", "0", "--top-p", "1.0", "--seed", "42",
           "--profile", a.profile]
    import hashlib as _hashlib
    bin_path = pathlib.Path(a.bin).resolve()
    meta = {"tag": a.tag, "cmd": cmd, "binary_sha256": _hashlib.sha256(bin_path.read_bytes()).hexdigest(),
            "env": {k: v for k, v in env.items()
                    if k.startswith(("STRATA_", "HIP_", "GPU_", "LD_"))},
            "prompt_sha256": _hashlib.sha256(prompt.encode()).hexdigest(),
            "prompt_chars": len(prompt), "requests": []}
    (out / "command.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    t_spawn = time.perf_counter()
    fo = (out / "server.out").open("wb")
    fe = (out / "server.err").open("wb")
    proc = subprocess.Popen(cmd, cwd=str(pathlib.Path(a.bin).resolve().parent), env=env,
                            stdout=fo, stderr=fe)
    try:
        ready_s = wait_ready("127.0.0.1", port, proc, a.load_timeout)
        meta["server_ready_s"] = round(ready_s, 3)
        meta["spawn_to_ready_s"] = round(time.perf_counter() - t_spawn, 3)
        payload = {
            "model": "nemochonk",
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": a.max_tokens,
            "temperature": 0.0,
            "top_p": 1.0,
            "stream": True,
            "reasoning_effort": a.reasoning,
        }
        for i in range(a.requests):
            rec = request_stream("127.0.0.1", port, payload, a.request_timeout)
            rec["request_index"] = i
            meta["requests"].append(rec)
            print(json.dumps(rec, ensure_ascii=False), flush=True)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=10)
        fo.close()
        fe.close()
    (out / "results.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    ok = all(r.get("status") == 200 and r.get("ttft_ms") is not None for r in meta["requests"])
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
