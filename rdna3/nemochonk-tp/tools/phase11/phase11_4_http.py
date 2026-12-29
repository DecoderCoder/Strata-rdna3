#!/usr/bin/env python3
"""Client-side OpenAI-compatible HTTP/SSE timing and correctness probes for Phase 11.4.

Measures cold request wall time, first SSE data event, first visible content/reasoning,
inter-event gaps, burst sizes, final server timings and finish reason. Supports prefix
reuse requests (same prompt twice), stop sequences, and client disconnect after N events.
"""
from __future__ import annotations
import argparse, http.client, json, pathlib, socket, statistics, sys, time


def summarize(vals):
    if not vals:
        return None
    s = sorted(vals)
    def q(p):
        return s[min(len(s) - 1, int(round(p * (len(s) - 1))))]
    return {"n": len(s), "min": min(s), "p50": q(.50), "p95": q(.95), "p99": q(.99), "max": max(s),
            "mean": statistics.mean(s)}


def request(host, port, model, prompt, gen, temp, top_p, stream=True, stop=None, timeout=240,
            cancel_after_events=None, raw_http=False):
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": gen,
        "temperature": temp,
        "top_p": top_p,
        "stream": stream,
    }
    if stop:
        body["stop"] = stop
    data = json.dumps(body).encode("utf-8")
    t0 = time.perf_counter()
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    conn.request("POST", "/v1/chat/completions", body=data,
                 headers={"Content-Type": "application/json", "Connection": "close"})
    resp = conn.getresponse()
    t_headers = time.perf_counter()
    rec = {
        "status": resp.status,
        "send_to_headers_ms": (t_headers - t0) * 1000.0,
        "events": [], "event_times_ms": [], "event_gaps_ms": [],
        "content": "", "reasoning": "", "first_data_ms": None,
        "first_visible_ms": None, "first_reasoning_ms": None, "total_ms": None,
        "finish_reason": None, "final_timings": None, "usage": None, "cancelled": False,
        "stop_leaked": False,
    }
    if stream:
        content_parts, reasoning_parts = [], []
        n_events = 0
        raw_lines = []
        while True:
            try:
                line = resp.readline()
            except (ConnectionResetError, BrokenPipeError, socket.timeout, OSError) as e:
                rec["read_error"] = str(e)
                break
            if not line:
                break
            now = time.perf_counter()
            if not (line.startswith(b"data:") or line.startswith(b"event:")):
                # Keep non-SSE error body snippets for diagnosis.
                if len(raw_lines) < 20 and line.strip():
                    raw_lines.append(line.decode("utf-8", "replace").strip())
                continue
            if not line.startswith(b"data:"):
                continue
            payload = line[5:].strip()
            if payload == b"[DONE]":
                continue
            try:
                ev = json.loads(payload.decode("utf-8"))
            except Exception:
                raw_lines.append(payload.decode("utf-8", "replace")[:200])
                continue
            tm = (now - t0) * 1000.0
            rec["events"].append({"t_ms": tm, "event": ev})
            rec["event_times_ms"].append(tm)
            rec["first_data_ms"] = tm if rec["first_data_ms"] is None else rec["first_data_ms"]
            if ev.get("usage"):
                rec["usage"] = ev["usage"]
            if ev.get("timings"):
                rec["final_timings"] = ev["timings"]
            choices = ev.get("choices") or []
            if choices:
                ch = choices[0]
                if ch.get("finish_reason"):
                    rec["finish_reason"] = ch["finish_reason"]
                delta = ch.get("delta") or {}
                if delta.get("content"):
                    piece = delta["content"]
                    content_parts.append(piece)
                    rec["first_visible_ms"] = tm if rec["first_visible_ms"] is None else rec["first_visible_ms"]
                if delta.get("reasoning_content"):
                    piece = delta["reasoning_content"]
                    reasoning_parts.append(piece)
                    rec["first_reasoning_ms"] = tm if rec["first_reasoning_ms"] is None else rec["first_reasoning_ms"]
            n_events += 1
            if cancel_after_events is not None and n_events >= cancel_after_events:
                rec["cancelled"] = True
                try:
                    conn.close()
                except Exception:
                    pass
                break
        rec["content"] = "".join(content_parts)
        rec["reasoning"] = "".join(reasoning_parts)
        et = rec["event_times_ms"]
        if et:
            rec["event_gaps_ms"] = [b - a for a, b in zip(et, et[1:])]
            # Burst sizes: consecutive SSE events separated by less than 0.25 ms.
            bursts = []
            cur = 1
            for g in rec["event_gaps_ms"]:
                if g < 0.25:
                    cur += 1
                else:
                    bursts.append(cur)
                    cur = 1
            bursts.append(cur)
            rec["burst_sizes"] = bursts
        if rec["content"] and rec["reasoning"]:
            rec["first_visible_ms"] = min(x for x in (rec["first_visible_ms"], rec["first_reasoning_ms"]) if x is not None)
        elif rec["reasoning"] and rec["first_visible_ms"] is None:
            rec["first_visible_ms"] = rec["first_reasoning_ms"]
        rec["total_ms"] = (time.perf_counter() - t0) * 1000.0
        rec["raw_lines"] = raw_lines[:20]
    else:
        raw = resp.read()
        rec["total_ms"] = (time.perf_counter() - t0) * 1000.0
        try:
            j = json.loads(raw.decode("utf-8"))
            rec["response"] = j
            ch = (j.get("choices") or [{}])[0]
            rec["finish_reason"] = ch.get("finish_reason")
            rec["content"] = (ch.get("message") or {}).get("content", "")
            rec["reasoning"] = (ch.get("message") or {}).get("reasoning_content", "")
            rec["usage"] = j.get("usage")
            rec["final_timings"] = j.get("timings")
        except Exception as e:
            rec["json_error"] = str(e)
            rec["raw"] = raw[:1000].decode("utf-8", "replace")
    if stop:
        for s in stop:
            if s and s in rec.get("content", ""):
                rec["stop_leaked"] = True
    # Do not dump full event arrays into summary unless asked.
    rec["event_count"] = len(rec["events"])
    return rec


def slim(rec):
    r = dict(rec)
    r.pop("events", None)
    r.pop("response", None)
    if "event_gaps_ms" in r:
        r["gap_summary"] = summarize(r["event_gaps_ms"])
        r.pop("event_gaps_ms", None)
    if "burst_sizes" in r:
        r["burst_summary"] = summarize(r["burst_sizes"])
        # keep full distribution small
        r["burst_hist"] = {}
        for b in r["burst_sizes"]:
            r["burst_hist"][str(b)] = r["burst_hist"].get(str(b), 0) + 1
        r.pop("burst_sizes", None)
    if "event_times_ms" in r:
        r["event_time_start_ms"] = r["event_times_ms"][0] if r["event_times_ms"] else None
        r["event_time_end_ms"] = r["event_times_ms"][-1] if r["event_times_ms"] else None
        r.pop("event_times_ms", None)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=18086)
    ap.add_argument("--model", default="strata")
    ap.add_argument("--workload", default="english")
    ap.add_argument("--prompt-file", default="")
    ap.add_argument("--prompt-text", default="")
    ap.add_argument("--gen", type=int, default=64)
    ap.add_argument("--temp", type=float, default=0.0)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--stop", action="append", default=[])
    ap.add_argument("--stream", type=int, default=1)
    ap.add_argument("--cancel-after-events", type=int, default=None)
    ap.add_argument("--timeout", type=int, default=240)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    diag = pathlib.Path("/home/decode/AI/strata-rdna3/build-nemochonk-phase-compact/results-opt/phase11/diagnostic/workloads")
    if a.prompt_text:
        prompt = a.prompt_text
    elif a.prompt_file:
        prompt = pathlib.Path(a.prompt_file).read_text(encoding="utf-8")
    else:
        prompt = (diag / f"{a.workload}.txt").read_text(encoding="utf-8").strip()
    results = []
    for i in range(a.repeat):
        rec = request(a.host, a.port, a.model, prompt, a.gen, a.temp, a.top_p,
                      stream=bool(a.stream), stop=a.stop or None, timeout=a.timeout,
                      cancel_after_events=a.cancel_after_events)
        # Prefix hit indicator comes from server timings cache_n/prompt_n; record delta explicitly.
        rec["repeat_index"] = i
        rec["prompt_sha256_len"] = len(prompt)
        results.append(rec)
        print(json.dumps(slim(rec), ensure_ascii=False), flush=True)
        # Brief gap between requests for prefix tests; same connection closed each request.
        time.sleep(0.05)
    if a.out:
        pathlib.Path(a.out).write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
