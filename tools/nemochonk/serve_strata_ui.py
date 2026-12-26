#!/usr/bin/env python3
"""Serve upstream Strata Web UI on :8090 and bridge its API/telemetry to NemoChonk TP on 127.0.0.1:8091.

The GUI files and hardware sampler come from the upstream Strata Terminal package. The TP engine only speaks
OpenAI chat + health/props/models, so this small boundary translates its real response timings into the /metrics
shape the web UI already renders.
"""
import collections
import http.client
import itertools
import json
import mimetypes
import os
import sys
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
# Prefer a checkout of this fork (repo root contains serve/telemetry.py and serve/web).
# Also support the server layout where the upstream package lives under strata-control/.
def _find_control_root():
    env = os.environ.get("STRATA_UI_CONTROL")
    candidates = ([env] if env else []) + [REPO_ROOT, HERE,
        os.path.join(HERE, "strata-control"), os.path.join(REPO_ROOT, "strata-control")]
    for c in candidates:
        if c and os.path.isfile(os.path.join(c, "serve", "telemetry.py")):
            return c
    raise SystemExit("cannot locate serve/telemetry.py (set STRATA_UI_CONTROL)")

CONTROL = _find_control_root()
WEB_ROOT = os.environ.get("STRATA_UI_WEB_ROOT") or os.path.join(CONTROL, "serve", "web")
UPSTREAM = (os.environ.get("STRATA_UI_UPSTREAM_HOST", "127.0.0.1"),
            int(os.environ.get("STRATA_UI_UPSTREAM_PORT", "8091")))
API_PREFIXES = ("/v1/", "/v1", "/models", "/props", "/slots", "/health", "/metrics", "/tokenize", "/detokenize",
                "/completion", "/api/", "/load", "/unload", "/settings", "/config", "/mcp")
CHAT_PATHS = ("/v1/chat/completions", "/chat/completions")

sys.path.insert(0, CONTROL)
from serve.telemetry import Telemetry  # noqa: E402

LOCK = threading.RLock()
TOTALS = {
    "since": time.time(), "requests": 0, "prompt_tokens": 0, "reused": 0, "output_tokens": 0,
    "prompt_ms": 0.0, "wrapup_ms": 0.0, "decode_ms": 0.0, "drafts_offered": 0, "drafts_accepted": 0,
}
HISTORY = collections.deque(maxlen=500)
ACTIVE = {}
REQ_IDS = itertools.count(1)
ENGINE_CACHE = {"at": 0.0, "info": None}


def _rate(entry, now):
    recent = [t for t in entry["token_times"] if now - t <= 5.0]
    if len(recent) < 2:
        return None
    return round((len(recent) - 1) / max(now - recent[0], 0.001), 1)


def _live_locked():
    active = sorted(ACTIVE.values(), key=lambda e: e["started"])
    if not active:
        return {"state": "idle", "queued": 0, "phase": None, "prompt_tokens": None, "prompt_read": None,
                "prompt_total": None, "generated": None, "max_tokens": None, "elapsed_s": None,
                "tok_s": None, "tok_s_mean": None, "prefill_tok_s_mean": None, "reused": 0,
                "tok_s_window_s": None}
    lead = active[0]
    now = time.monotonic()
    reading = lead["first_token"] is None
    rate = None if reading else _rate(lead, now)
    return {
        "state": "reading" if reading else "generating",
        "queued": max(0, len(active) - 1),
        "phase": None if reading else "generating",
        "prompt_tokens": lead["prompt_tokens"],
        "prompt_read": None,
        "prompt_total": None,
        "generated": None if reading else lead["generated"],
        "max_tokens": lead["max_tokens"],
        "elapsed_s": round(time.time() - lead["started"], 1),
        "tok_s": rate,
        "tok_s_mean": rate,
        "prefill_tok_s_mean": None,
        "reused": 0,
        "tok_s_window_s": 5.0,
    }


def _sampler_extra():
    with LOCK:
        live = _live_locked()
    return {"tok_s": live["tok_s"], "prefill_tok_s_mean": live["prefill_tok_s_mean"]}


TELEMETRY = Telemetry(gpu_indices=[0, 1], amd=True, extra=_sampler_extra)


def begin_request(spec):
    with LOCK:
        seq = next(REQ_IDS)
        entry = {
            "seq": seq, "id": "nc-%d" % seq, "started": time.time(), "t0": time.monotonic(),
            "stream": bool(spec.get("stream")), "max_tokens": spec.get("max_completion_tokens") or spec.get("max_tokens"),
            "generated": 0, "prompt_tokens": None, "token_times": collections.deque(maxlen=512),
            "first_token": None, "result": None,
        }
        ACTIVE[seq] = entry
        return entry


def observe_delta(entry):
    now = time.monotonic()
    with LOCK:
        entry["generated"] += 1
        if entry["first_token"] is None:
            entry["first_token"] = now
        entry["token_times"].append(now)


def record_payload(entry, payload):
    usage = payload.get("usage") or {}
    timings = payload.get("timings") or {}
    choices = payload.get("choices") or []
    finish_reason = None
    if choices and isinstance(choices[0], dict):
        finish_reason = choices[0].get("finish_reason")
    with LOCK:
        entry["result"] = {"usage": usage, "timings": timings, "finish_reason": finish_reason}
        if isinstance(usage.get("prompt_tokens"), int):
            entry["prompt_tokens"] = usage["prompt_tokens"]
        elif isinstance(timings.get("prompt_n"), int):
            entry["prompt_tokens"] = timings["prompt_n"]


def finish_request(entry, failure=None):
    now_wall, now_mono = time.time(), time.monotonic()
    with LOCK:
        if ACTIVE.pop(entry["seq"], None) is None:
            return
        result = entry.get("result") or {}
        usage = result.get("usage") or {}
        timings = result.get("timings") or {}
        prompt_tokens = int(usage.get("prompt_tokens") or timings.get("prompt_n") or entry.get("prompt_tokens") or 0)
        output_tokens = int(usage.get("completion_tokens") or timings.get("predicted_n") or entry["generated"] or 0)
        reused = int(timings.get("cache_n") or 0)
        prompt_ms = float(timings.get("prompt_ms") or 0.0)
        decode_ms = float(timings.get("predicted_ms") or 0.0)
        decode_tok_s = timings.get("predicted_per_second")
        if decode_tok_s is None and decode_ms > 0 and int(timings.get("predicted_n") or 0) > 1:
            decode_tok_s = int(timings["predicted_n"]) / (decode_ms / 1000.0)
        decode_tok_s = round(float(decode_tok_s), 1) if decode_tok_s is not None else None
        hit = timings.get("vram_hit_pct")
        hit_rate = round(float(hit) / 100.0, 4) if isinstance(hit, (int, float)) else None
        finish = result.get("finish_reason")
        if failure == "disconnect":
            finish = "disconnect"
        elif failure:
            finish = "error"
        elif not finish:
            finish = "stop" if output_tokens else "error"
        duration = round(now_wall - entry["started"], 1)
        row = {
            "id": entry["id"], "time": entry["started"], "duration_s": duration, "finish": finish,
            "prompt_tokens": prompt_tokens, "reused": reused, "output_tokens": output_tokens,
            "prompt_ms": prompt_ms, "decode_ms": decode_ms, "decode_tok_s": decode_tok_s,
            "hit_rate": hit_rate, "stream": entry["stream"], "wallclock_s": duration,
            "first_token_s": round(entry["first_token"] - entry["t0"], 3) if entry["first_token"] else None,
            "drafts_offered": 0, "drafts_accepted": 0,
        }
        HISTORY.append(row)
        TOTALS["requests"] += 1
        TOTALS["prompt_tokens"] += prompt_tokens
        TOTALS["reused"] += reused
        TOTALS["output_tokens"] += output_tokens
        TOTALS["prompt_ms"] += prompt_ms
        TOTALS["decode_ms"] += decode_ms


def fetch_engine_json(path, timeout=1.5):
    try:
        conn = http.client.HTTPConnection(UPSTREAM[0], UPSTREAM[1], timeout=timeout)
        conn.request("GET", path)
        r = conn.getresponse()
        body = r.read()
        conn.close()
        if r.status != 200:
            return None
        return json.loads(body.decode("utf-8"))
    except Exception:
        return None


def engine_info():
    with LOCK:
        active = bool(ACTIVE)
        cached = ENGINE_CACHE["info"]
        age = time.monotonic() - ENGINE_CACHE["at"]
    # The standalone TP HTTP loop handles one request at a time; never block /metrics behind a live completion.
    if cached is not None and (active or age < 5.0):
        return cached
    if active:
        return cached
    health = fetch_engine_json("/health")
    if not health:
        with LOCK:
            ENGINE_CACHE["info"] = None
        return None
    props = fetch_engine_json("/props") or {}
    model = health.get("model") or props.get("model_path") or "nemochonk"
    info = {"model": model, "max_context": health.get("max_ctx") or (props.get("default_generation_settings") or {}).get("n_ctx") or 0}
    experts = health.get("total_experts")
    if isinstance(experts, int) and experts > 0:
        info["experts"] = experts
        info["expert_slots"] = health.get("vram_experts") or experts
    if health.get("arch"):
        info["arch"] = health["arch"]
    if health.get("gpus"):
        info["gpus"] = health["gpus"]
    if isinstance(health.get("mtp"), bool):
        info["mtp"] = health["mtp"]
    with LOCK:
        ENGINE_CACHE.update(at=time.monotonic(), info=info)
    return info


def metrics_payload(all_requests=False):
    info = engine_info()
    if info is None:
        return None
    tel = TELEMETRY.snapshot()
    with LOCK:
        live = _live_locked()
        rows = list(HISTORY)[::-1]
        kept = len(HISTORY)
        totals = dict(TOTALS)
    return {
        "engine": info, "live": live, "requests": rows if all_requests else rows[:12], "requests_kept": kept,
        "totals": totals, "conversation_cache": None, "hardware": tel["now"], "hardware_static": tel["static"],
        "history": tel["history"], "time": time.time(),
    }


def is_api(path):
    return path == "/health" or any(path == p or path.startswith(p if p.endswith("/") else p + "/") for p in API_PREFIXES)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        sys.stderr.write("[strata-ui] " + (fmt % args) + "\n")

    def _json(self, status, obj):
        data = json.dumps(obj, separators=(",", ":")).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        try:
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            pass
        self.close_connection = True

    def _relay_tracked(self, r, entry, sse):
        failure = None
        try:
            if sse:
                pending = b""
                while True:
                    chunk = r.read(4096)
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    self.wfile.flush()
                    pending += chunk
                    while b"\n" in pending:
                        line, pending = pending.split(b"\n", 1)
                        line = line.strip()
                        if not line.startswith(b"data:"):
                            continue
                        raw = line[5:].strip()
                        if raw == b"[DONE]":
                            continue
                        try:
                            payload = json.loads(raw.decode("utf-8"))
                        except Exception:
                            continue
                        choices = payload.get("choices") or []
                        if choices and isinstance(choices[0], dict):
                            delta = choices[0].get("delta") or {}
                            if delta.get("content") or delta.get("reasoning_content"):
                                observe_delta(entry)
                        if payload.get("usage") or payload.get("timings") or (
                                choices and isinstance(choices[0], dict) and choices[0].get("finish_reason")):
                            record_payload(entry, payload)
            else:
                chunks = []
                while True:
                    chunk = r.read(8192)
                    if not chunk:
                        break
                    chunks.append(chunk)
                data = b"".join(chunks)
                self.wfile.write(data)
                self.wfile.flush()
                try:
                    record_payload(entry, json.loads(data.decode("utf-8")))
                except Exception:
                    pass
        except (BrokenPipeError, ConnectionResetError):
            failure = "disconnect"
        except Exception:
            failure = "upstream error"
        return failure

    def _proxy(self, method):
        length = int(self.headers.get("Content-Length", "0") or "0")
        body = self.rfile.read(length) if length > 0 else None
        path_only = urllib.parse.urlsplit(self.path).path
        track = method == "POST" and path_only in CHAT_PATHS
        entry = None
        spec = {}
        if track:
            try:
                spec = json.loads((body or b"{}").decode("utf-8"))
                if not isinstance(spec, dict):
                    spec = {}
            except Exception:
                spec = {}
            entry = begin_request(spec)
        headers = {}
        for k, v in self.headers.items():
            if k.lower() in ("host", "connection", "proxy-connection", "transfer-encoding", "keep-alive"):
                continue
            headers[k] = v
        headers["Accept-Encoding"] = "identity"
        conn = None
        try:
            conn = http.client.HTTPConnection(UPSTREAM[0], UPSTREAM[1], timeout=600)
            conn.request(method, self.path, body=body, headers=headers)
            r = conn.getresponse()
            content_type = (r.getheader("Content-Type") or "").lower()
            tracked_ok = bool(entry and r.status == 200 and "application/json" in content_type or
                              entry and r.status == 200 and "text/event-stream" in content_type)
            self.send_response(r.status, r.reason)
            hop = {"connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te", "trailers",
                   "transfer-encoding", "upgrade", "content-length"}
            for k, v in r.getheaders():
                if k.lower() not in hop:
                    self.send_header(k, v)
            self.send_header("Connection", "close")
            self.end_headers()
            failure = None
            if tracked_ok:
                sse = bool(spec.get("stream")) or "text/event-stream" in content_type
                failure = self._relay_tracked(r, entry, sse)
            else:
                try:
                    while True:
                        chunk = r.read(8192)
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    failure = "disconnect"
                except Exception:
                    failure = "upstream error"
                if entry and failure is None:
                    failure = "http %s" % r.status
            if entry:
                finish_request(entry, failure)
                entry = None
            r.close()
        except (BrokenPipeError, ConnectionResetError):
            if entry:
                finish_request(entry, "disconnect")
                entry = None
        except Exception as e:
            if entry:
                finish_request(entry, "upstream unavailable")
                entry = None
            try:
                msg = ('{"error":"upstream unavailable: %s"}' % str(e).replace('"', "'")).encode()
                self.send_response(502)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(msg)))
                self.end_headers()
                self.wfile.write(msg)
            except Exception:
                pass
        finally:
            if entry:
                finish_request(entry, "upstream unavailable")
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass
        self.close_connection = True

    def _static(self, path_only):
        rel = urllib.parse.unquote(path_only).lstrip("/")
        if not rel:
            rel = "index.html"
        norm = os.path.normpath(rel)
        if norm.startswith("..") or os.path.isabs(norm):
            self.send_error(403)
            return
        if norm.startswith("web" + os.sep):
            norm = norm[len("web" + os.sep):]
        fp = os.path.join(WEB_ROOT, norm)
        if not os.path.isfile(fp):
            self.send_error(404)
            return
        try:
            with open(fp, "rb") as f:
                data = f.read()
        except OSError:
            self.send_error(404)
            return
        ctype = mimetypes.guess_type(fp)[0] or "application/octet-stream"
        if fp.endswith(".woff2"):
            ctype = "font/woff2"
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        try:
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_GET(self):
        parsed = urllib.parse.urlsplit(self.path)
        path = parsed.path
        if path == "/metrics":
            all_requests = urllib.parse.parse_qs(parsed.query).get("requests", [""])[0] == "all"
            data = metrics_payload(all_requests)
            if data is None:
                return self._json(503, {"error": {"message": "NemoChonk TP engine is not reachable"}})
            return self._json(200, data)
        if path == "/api/expert-heat":
            return self._json(404, {"error": {"message": "NemoChonk TP does not save an expert profile"}})
        if path == "/mcp":
            return self._json(200, {"servers": [], "tools": 0})
        if path == "/settings":
            return self._json(200, {"shared": False, "defaults": {}})
        if is_api(path):
            return self._proxy("GET")
        return self._static(path)

    def do_HEAD(self):
        path = urllib.parse.urlsplit(self.path).path
        if is_api(path):
            return self._proxy("HEAD")
        self.send_response(200)
        self.end_headers()

    def do_POST(self):
        path = urllib.parse.urlsplit(self.path).path
        if path == "/settings":
            return self._json(501, {"error": {"message": "Shared defaults are not supported by the NemoChonk TP bridge"}})
        return self._proxy("POST")

    def do_PUT(self):
        return self._proxy("PUT")

    def do_DELETE(self):
        return self._proxy("DELETE")

    def do_OPTIONS(self):
        return self._proxy("OPTIONS")


if __name__ == "__main__":
    host = sys.argv[1] if len(sys.argv) > 1 else "0.0.0.0"
    port = int(sys.argv[2]) if len(sys.argv) > 2 else 8090
    ThreadingHTTPServer.daemon_threads = True
    srv = ThreadingHTTPServer((host, port), Handler)
    print(f"[strata-ui] Strata Web UI on http://{host}:{port}/ -> API bridge http://{UPSTREAM[0]}:{UPSTREAM[1]}", flush=True)
    srv.serve_forever()
