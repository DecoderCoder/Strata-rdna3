#!/usr/bin/env python3
"""Krater-compatible six-write + ~25K Hamburg read probe for NemoChonk.

Each request runs in its own short-lived CLI process.  Production services are
never touched.  The frozen prompts are loaded from ``fixtures/krater`` so running
``read`` alone is byte-identical to running the complete suite.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import signal
import statistics
import subprocess
import sys
import time
from pathlib import Path

from krater_fixtures import FIXTURE_DIR, load_fixtures

ROOT = Path("/home/decode/AI/strata-rdna3")
BUILD = ROOT / "build-nemochonk-phase-compact"
BIN = BUILD / "strata-nemochonk-pr"
MODEL = Path("/home/decode/AI/models/NemoChonk-Nano-95B-A7B-Preview-Uncensored-GGUF/MXFP4_MOE")
PROFILE = ROOT / "src-nemochonk/rdna3/nemochonk-tp/tools/nemochonk.eprof.mixed"
OUT_DIR = BUILD / "results-opt/phase5/krater_probe"
REF_BIN = BUILD / "results-opt/phase5/ref-fdce685c"

# Long-prompt read presets.  Stage is kept >= top-k (8) and <= spill.  Spill is
# chosen per chunk from the free-VRAM geometry; overrides remain available from
# the CLI for tuning without editing this file.
READ_CONFIGS = {
    "original": {
        "ctx": 32768, "gen": 500, "chunk": 512, "spill": 16, "stage": 10,
        "phase_resident": 0, "phase_policy": None, "fast_reload": None,
        "spill_decode_ring": 1,
    },
    "chunk1024": {
        "ctx": 32768, "gen": 500, "chunk": 1024, "spill": 16, "stage": 10,
        "phase_resident": 1, "phase_policy": "krater", "fast_reload": 1,
        "spill_decode_ring": 1,
    },
    "chunk2048": {
        "ctx": 32768, "gen": 500, "chunk": 2048, "spill": 20, "stage": 10,
        "phase_resident": 1, "phase_policy": "krater", "fast_reload": 1,
        "spill_decode_ring": 1,
    },
    "chunk4096": {
        "ctx": 32768, "gen": 500, "chunk": 4096, "spill": 40, "stage": 12,
        "phase_resident": 1, "phase_policy": "krater", "fast_reload": 1,
        "spill_decode_ring": 1,
    },
    "chunk8192": {
        "ctx": 32768, "gen": 500, "chunk": 8192, "spill": 46, "stage": 16,
        "phase_resident": 1, "phase_policy": "krater", "fast_reload": 1,
        "spill_decode_ring": 1,
    },
    "chunk16384": {
        "ctx": 32768, "gen": 500, "chunk": 16384, "spill": 72, "stage": 16,
        "phase_resident": 1, "phase_policy": "krater", "fast_reload": 1,
        "spill_decode_ring": 1,
    },
}
READ_CONFIGS["fastest"] = dict(READ_CONFIGS["chunk4096"])

WRITE_CONFIG = {
    "ctx": 8192, "gen": 400, "chunk": 192, "spill": 0, "stage": 20,
    "phase_resident": 0, "phase_policy": None, "fast_reload": None,
    "spill_decode_ring": None,
}

COMMON_ENV = {
    "LD_LIBRARY_PATH": "/opt/rocm/core-10.2/lib:/opt/rocm/lib",
    "HIP_VISIBLE_DEVICES": "0,1", "GPU_MAX_HW_QUEUES": "8", "STRATA_NO_ARENA_THP": "1",
    "STRATA_NC_DENSE_Q8": "1", "STRATA_NC_DENSE_Q4": "1", "STRATA_NC_PROGRESS": "0",
    "STRATA_NC_Q4_WMMA_DECODE": "0",
}

PP_RE = re.compile(r"pp: (\d+) tok in ([\d.]+)s \(([\d.]+) tok/s\)")
TG_RE = re.compile(r"tg: (\d+) tok in ([\d.]+)s \(([\d.]+) tok/s\)")
LOAD_RE = re.compile(r"\[nc\] Loaded TP=.*? in ([\d.]+)s.*?chunk=(\d+)")
LOAD_RE_NONTP = re.compile(r"\[nc\] Loaded in ([\d.]+)s.*?chunk=(\d+)")
PHASE_RE = re.compile(
    r"\[nc-tp\]\[phase\] prefill->decode resident: total_ms=([\d.]+) shrink_ms=([\d.]+) "
    r"extend_bytes=(\d+) reload_bytes=(\d+) cold_H2D_bytes=([\d.]+) GiB ranks=(\d+) "
    r"resident_cold=(\d+)/(\d+) missing_tail=(\d+) mapped_host_fallback=(\d+)")
FAST_RELOAD_RE = re.compile(r"fast_reload=(\d+) copies=(\d+)")
FALLBACK_RE = re.compile(r"load out of memory at chunk (\d+); retrying with chunk (\d+)")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def model_manifest(model: Path) -> dict:
    files = []
    for p in sorted(model.glob("*.gguf")):
        st = p.stat()
        files.append({"name": p.name, "bytes": st.st_size, "mtime_ns": st.st_mtime_ns})
    return {"path": str(model), "files": files}


def _read_int(path: Path):
    try:
        return int(path.read_text().strip())
    except (OSError, ValueError):
        return None


class HardwareMonitor:
    """Poll sysfs VRAM/temperature independently of the child process."""
    def __init__(self, interval=0.05):
        self.interval = interval
        self.cards = {}
        for total_path in sorted(Path("/sys/class/drm").glob("card*/device/mem_info_vram_total")):
            total = _read_int(total_path)
            if not total or total < (20 << 30):
                continue
            card = total_path.parent.parent.name
            hwmon = sorted((total_path.parent / "hwmon").glob("hwmon*"))
            temps = []
            if hwmon:
                for p in sorted(hwmon[0].glob("temp*_input")):
                    if _read_int(p) is not None:
                        temps.append(p)
            self.cards[card] = {
                "total": total, "used_path": total_path.parent / "mem_info_vram_used",
                "temp_paths": temps,
            }
        self.initial = {}
        self.peak = {}
        self.temp_max = {}
        self.samples = 0

    def sample_once(self):
        for card, info in self.cards.items():
            used = _read_int(info["used_path"])
            if used is not None:
                self.peak[card] = max(self.peak.get(card, 0), used)
                if card not in self.initial:
                    self.initial[card] = used
            for p in info["temp_paths"]:
                val = _read_int(p)
                if val is not None:
                    self.temp_max[card] = max(self.temp_max.get(card, 0), val)
        self.samples += 1

    def run(self, stop: "threading.Event"):
        while not stop.is_set():
            self.sample_once()
            stop.wait(self.interval)
        self.sample_once()


def selected_env(cfg: dict, spill_stats_path: Path | None, spill_stats_every: int) -> dict:
    env = {k: v for k, v in os.environ.items() if not k.startswith("STRATA_NC_")}
    env.update(COMMON_ENV)
    env["STRATA_NC_TP_SPILL"] = str(cfg["spill"])
    env["STRATA_NC_TP_SPILL_STAGE"] = str(cfg["stage"])
    if cfg.get("spill_decode_ring") is not None:
        env["STRATA_NC_SPILL_DECODE_RING"] = str(cfg["spill_decode_ring"])
    env["STRATA_NC_TP_PHASE_RESIDENT"] = str(cfg["phase_resident"])
    if cfg.get("phase_policy"):
        env["STRATA_NC_TP_PHASE_POLICY"] = str(cfg["phase_policy"])
    if cfg.get("fast_reload") is not None:
        env["STRATA_NC_TP_FAST_RELOAD"] = str(cfg["fast_reload"])
    if spill_stats_path is not None:
        env["STRATA_NC_ENABLE_SPILL_STATS"] = "1"
        env["STRATA_NC_SPILL_STATS_PATH"] = str(spill_stats_path)
        env["STRATA_NC_SPILL_STATS_EVERY"] = str(max(1, spill_stats_every))
    else:
        env["STRATA_NC_ENABLE_SPILL_STATS"] = "0"
    return env


def _parse_spill_stats(path: Path) -> dict | None:
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    entries = data.get("entries", [])
    keys = (
        "h2d_bytes", "h2d_calls", "ring_gpu_bytes", "ring_gpu_copies", "ring_gpu_hits",
        "ring_gpu_misses", "sel_resident", "sel_spilled", "prefill_copies", "prefill_batches",
        "prefill_cache_hits", "prefill_cache_bytes_saved",
        "wait_count", "phase_hot_hits", "phase_base_cold_hits", "phase_ext_cold_hits",
        "phase_missing_host_hits", "phase_local_lookups",
    )
    totals = {k: sum(int(e.get(k, 0)) for e in entries) for k in keys}
    totals["ring_copy_ms"] = sum(float(e.get("ring_copy_ms", 0.0)) for e in entries)
    totals["wait_ms"] = sum(float(e.get("wait_ms", 0.0)) for e in entries)
    totals["copy_ms"] = sum(float(e.get("copy_ms", 0.0)) for e in entries)
    totals["prefill_span_ms"] = sum(float(e.get("prefill_span_ms", 0.0)) for e in entries)
    totals["phase_reload_calls"] = data.get("phase_reload_calls")
    totals["phase_reload_ms"] = data.get("phase_reload_ms")
    totals["phase_reload_bytes"] = data.get("phase_reload_bytes")
    totals["phase_extend_bytes"] = data.get("phase_extend_bytes")
    totals["entries"] = len(entries)
    return totals


def run_request(tag: str, prompt: str, cfg: dict, args, run_dir: Path, spill_stats: bool) -> dict:
    run_dir.mkdir(parents=True, exist_ok=True)
    temp_val = args.temp if getattr(args, "temp", None) is not None else 1.0
    top_p_val = args.top_p if getattr(args, "top_p", None) is not None else 0.95
    cmd = [
        str(args.bin), "--model", str(args.model), "--chat", prompt, "--gen", str(cfg["gen"]),
        "--gpus", "2", "--tp", "2", "--ctx", str(cfg["ctx"]), "--chunk", str(cfg["chunk"]),
        "--mtp", "0", "--cuda-graph", "0", "--cpu-threads", "32",
        "--reasoning", "low", "--temp", str(temp_val), "--top-p", str(top_p_val), "--kv", "bf16",
    ]
    if getattr(args, "seed", None) is not None:
        cmd += ["--seed", str(args.seed)]
    if tag.startswith("read_"):
        cmd += ["--expert-profile", str(args.profile)]
    stats_path = run_dir / f"{tag}.spill.json" if spill_stats else None
    if stats_path is not None and stats_path.exists():
        stats_path.unlink()
    env = selected_env(cfg, stats_path, args.spill_stats_every)
    for item in getattr(args, "env", []) or []:
        if "=" not in item:
            raise ValueError(f"--env expects KEY=VALUE, got {item!r}")
        key, value = item.split("=", 1)
        env[key] = value
    time_file = run_dir / f"{tag}.time.txt"
    wrapped = ["/usr/bin/time", "-v", "-o", str(time_file)] + cmd
    start = time.perf_counter()
    proc = subprocess.Popen(wrapped, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            bufsize=0, start_new_session=True)
    stdout_buf = bytearray()
    stderr_buf = bytearray()
    line_times = {}
    first_stdout = {"t": None}

    import threading
    def pump_out():
        fd = proc.stdout.fileno()
        while True:
            b = os.read(fd, 65536)
            if not b:
                break
            now = time.perf_counter() - start
            if first_stdout["t"] is None:
                first_stdout["t"] = now
            stdout_buf.extend(b)

    def pump_err():
        fd = proc.stderr.fileno()
        pending = b""
        while True:
            b = os.read(fd, 65536)
            if not b:
                break
            pending += b
            while b"\n" in pending:
                line, pending = pending.split(b"\n", 1)
                stderr_buf.extend(line + b"\n")
                now = time.perf_counter() - start
                text = line.decode("utf-8", errors="replace")
                if text.startswith("[nc] Loaded"):
                    line_times.setdefault("loaded", now)
                if text.startswith("[nc-tp][phase]"):
                    line_times.setdefault("phase", now)
                if text.startswith("[nc] pp:"):
                    line_times.setdefault("pp_done", now)
        if pending:
            stderr_buf.extend(pending)

    monitor = HardwareMonitor()
    monitor.sample_once()
    stop = threading.Event()
    mon_thread = threading.Thread(target=monitor.run, args=(stop,), daemon=True)
    mon_thread.start()
    t_out = threading.Thread(target=pump_out, daemon=True)
    t_err = threading.Thread(target=pump_err, daemon=True)
    t_out.start()
    t_err.start()
    timed_out = False
    try:
        proc.wait(timeout=args.timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait(timeout=10)
    wall = time.perf_counter() - start
    stop.set()
    mon_thread.join(timeout=2)
    t_out.join(timeout=2)
    t_err.join(timeout=2)
    rc = proc.returncode
    out_path = run_dir / f"{tag}.out"
    err_path = run_dir / f"{tag}.err"
    out_path.write_bytes(bytes(stdout_buf))
    err_path.write_bytes(bytes(stderr_buf))
    stdout_text = bytes(stdout_buf).decode("utf-8", errors="replace")
    stderr_text = bytes(stderr_buf).decode("utf-8", errors="replace")

    m_load = LOAD_RE.search(stderr_text) or LOAD_RE_NONTP.search(stderr_text)
    m_pp = PP_RE.search(stderr_text)
    m_tg = TG_RE.search(stderr_text)
    phase_matches = PHASE_RE.findall(stderr_text)
    fast_matches = FAST_RELOAD_RE.findall(stderr_text)
    fallbacks = [{"from": int(a), "to": int(b)} for a, b in FALLBACK_RE.findall(stderr_text)]
    actual_chunk = int(m_load.group(2)) if m_load else None
    fallback_occurred = bool(fallbacks) or (
        actual_chunk is not None and actual_chunk != int(cfg["chunk"]))

    # /usr/bin/time -v reports maximum RSS for the wrapped engine.
    max_rss_kb = None
    if time_file.exists():
        text = time_file.read_text(encoding="utf-8", errors="replace")
        m_rss = re.search(r"Maximum resident set size \(kbytes\):\s*(\d+)", text)
        if m_rss:
            max_rss_kb = int(m_rss.group(1))

    phase = None
    if phase_matches:
        (total_ms, shrink_ms, extend_bytes, reload_bytes, cold_gib, ranks,
         resident_cold, full_cold, missing_tail, fallback_tail) = phase_matches[-1]
        phase = {
            "total_ms": float(total_ms),
            "shrink_ms": float(shrink_ms),
            "extend_bytes": int(extend_bytes),
            "reload_bytes": int(reload_bytes),
            "cold_H2D_gib": float(cold_gib),
            "ranks": int(ranks),
            "resident_cold": int(resident_cold),
            "full_cold": int(full_cold),
            "missing_tail": int(missing_tail),
            "mapped_host_fallback": int(fallback_tail),
        }
        if fast_matches:
            phase["fast_reload"] = int(fast_matches[-1][0])
            phase["reload_copies"] = int(fast_matches[-1][1])

    spill_stats_data = _parse_spill_stats(stats_path) if stats_path is not None else None
    prompt_tok = int(m_pp.group(1)) if m_pp else None
    pp_s = float(m_pp.group(2)) if m_pp else None
    pp_tps = float(m_pp.group(3)) if m_pp else None
    tg_tok = int(m_tg.group(1)) if m_tg else None
    tg_s = float(m_tg.group(2)) if m_tg else None
    tg_tps = float(m_tg.group(3)) if m_tg else None
    hit_match = re.search(r"VRAM expert hits: ([0-9.]+)% \((\d+)/(\d+), promos=(\d+)\)", stderr_text)

    result = {
        "tag": tag,
        "config": cfg,
        "rc": rc,
        "timed_out": timed_out,
        "wall_s": round(wall, 3),
        "load_internal_s": float(m_load.group(1)) if m_load else None,
        "load_wall_s": round(line_times.get("loaded"), 3) if line_times.get("loaded") is not None else None,
        "requested_chunk": int(cfg["chunk"]),
        "actual_chunk": actual_chunk,
        "auto_chunk_fallback": fallback_occurred,
        "fallback_events": fallbacks,
        "prompt_tok": prompt_tok,
        "pp_s": pp_s,
        "pp_tps": pp_tps,
        "tg_tok": tg_tok,
        "tg_s": tg_s,
        "tg_tps": tg_tps,
        "first_token_latency_s": round(first_stdout["t"], 4) if first_stdout["t"] is not None else None,
        "first_token_after_load_s": round(first_stdout["t"] - line_times["loaded"], 4)
            if first_stdout["t"] is not None and line_times.get("loaded") is not None else None,
        "phase_transition_ms": phase["total_ms"] if phase else None,
        "phase": phase,
        "total_request_s": round(wall, 3),
        "vram_expert_hit_pct": float(hit_match.group(1)) if hit_match else None,
        "vram_expert_hit_count": int(hit_match.group(2)) if hit_match else None,
        "vram_expert_lookups": int(hit_match.group(3)) if hit_match else None,
        "peak_vram_used_bytes": monitor.peak,
        "peak_vram_gib": {k: round(v / (1 << 30), 3) for k, v in monitor.peak.items()},
        "initial_vram_used_bytes": monitor.initial,
        "vram_peak_gib": round(max(monitor.peak.values()) / (1 << 30), 3) if monitor.peak else None,
        "vram_samples": monitor.samples,
        "gpu_temp_c_max": {k: round(v / 1000.0, 2) for k, v in monitor.temp_max.items()},
        "max_rss_kb": max_rss_kb,
        "max_rss_gib": round(max_rss_kb / (1024.0 * 1024.0), 3) if max_rss_kb is not None else None,
        "spill_stats": spill_stats_data,
        "binary": str(args.bin),
        "binary_sha256": args.binary_sha256,
        "model": args.model_info,
        "prompt_sha256": sha256_bytes(prompt.encode("utf-8")),
        "env_selected": {k: v for k, v in env.items() if k.startswith(("STRATA_NC_", "HIP_VISIBLE", "GPU_MAX"))},
        "out_path": str(out_path),
        "err_path": str(err_path),
        "time_path": str(time_file),
    }
    line = "[nc] pp:"
    m = re.search(r"(\[nc\] pp:.*)", stderr_text)
    if m:
        result["line"] = m.group(1).strip()
    else:
        result["line"] = ""
    return result, stdout_text


def resolve_read_cfg(name: str, args) -> dict:
    if name in READ_CONFIGS:
        cfg = dict(READ_CONFIGS[name])
    else:
        # Custom label starts from fastest; explicit overrides below must provide geometry.
        cfg = dict(READ_CONFIGS["fastest"])
    overrides = {
        "ctx": args.ctx, "gen": args.gen, "chunk": args.chunk, "spill": args.spill,
        "stage": args.stage, "phase_resident": args.phase_resident,
        "phase_policy": args.phase_policy, "fast_reload": args.fast_reload,
        "spill_decode_ring": args.spill_decode_ring,
    }
    for key, value in overrides.items():
        if value is not None:
            cfg[key] = value
    return cfg


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("what", nargs="?", choices=("all", "write", "read"), default="all")
    parser.add_argument("--config", default="fastest", help="read preset or custom label")
    parser.add_argument("--configs", help="comma-separated read presets for a sweep")
    parser.add_argument("--list-configs", action="store_true")
    parser.add_argument("--bin", type=Path, default=BIN)
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--profile", type=Path, default=PROFILE)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--fixture-dir", type=Path, default=FIXTURE_DIR)
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument("--ctx", type=int)
    parser.add_argument("--gen", type=int)
    parser.add_argument("--chunk", type=int)
    parser.add_argument("--spill", type=int)
    parser.add_argument("--stage", type=int)
    parser.add_argument("--phase-resident", type=int, choices=(0, 1))
    parser.add_argument("--phase-policy", choices=("krater", "static", "none"))
    parser.add_argument("--fast-reload", type=int, choices=(0, 1))
    parser.add_argument("--spill-decode-ring", type=int, choices=(0, 1))
    parser.add_argument("--spill-stats", dest="spill_stats", action="store_true", default=True)
    parser.add_argument("--no-spill-stats", dest="spill_stats", action="store_false")
    parser.add_argument("--spill-stats-every", type=int, default=1)
    parser.add_argument("--temp", type=float, help="sampling temperature (default 1.0, original)")
    parser.add_argument("--top-p", type=float, help="nucleus top-p (default 0.95, original)")
    parser.add_argument("--seed", type=int, help="sampling seed (default engine 42)")
    parser.add_argument("--env", action="append", default=[], help="extra KEY=VALUE environment override")
    parser.add_argument("--label", help="override output tag for read")
    args = parser.parse_args()
    if args.list_configs:
        print(json.dumps(READ_CONFIGS, indent=2))
        return 0
    if args.spill_stats_every < 1:
        parser.error("--spill-stats-every must be >= 1")
    args.bin = args.bin.resolve(strict=True)
    args.model = args.model.resolve(strict=True)
    args.profile = args.profile.resolve(strict=True)
    args.binary_sha256 = sha256_file(args.bin)
    args.model_info = model_manifest(args.model)
    fixtures = load_fixtures(args.fixture_dir)
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    read_names = ([n.strip() for n in args.configs.split(",") if n.strip()]
                  if args.configs else [args.config])
    results = []

    if args.what in ("all", "write"):
        write_dir = out_dir / "writes"
        for item in fixtures["writes"]:
            cfg = dict(WRITE_CONFIG)
            r, stdout_text = run_request(item["tag"], item["prompt"], cfg, args, write_dir,
                                         spill_stats=False)
            r.update({"kind": "write", "task": item["name"], "thinking": item["thinking"],
                      "prompt_file": item["prompt_file"]})
            results.append(r)
            print(json.dumps({k: r.get(k) for k in (
                "kind", "task", "config", "rc", "wall_s", "load_internal_s", "prompt_tok",
                "pp_s", "pp_tps", "tg_tok", "tg_s", "tg_tps", "first_token_latency_s",
                "phase_transition_ms", "total_request_s", "vram_peak_gib", "max_rss_gib")},
                ensure_ascii=False), flush=True)
            (out_dir / f"results_{args.what}.json").write_text(
                json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    if args.what in ("all", "read"):
        for name in read_names:
            cfg = resolve_read_cfg(name, args)
            if cfg["phase_resident"] and not (8 <= cfg["stage"] <= cfg["spill"]):
                parser.error("phase mode requires top-k <= stage <= spill")
            run_dir = out_dir / ("read" if len(read_names) == 1 else name)
            tag = args.label or "read_25k"
            r, stdout_text = run_request(tag, fixtures["read"]["prompt"], cfg, args,
                                         run_dir, spill_stats=args.spill_stats and cfg["spill"] > 0)
            expected = fixtures["read"]["expected_answer"]
            r.update({
                "kind": "read", "task": fixtures["read"]["name"], "config_name": name,
                "expected_answer": expected,
                "found": expected in stdout_text,
                "expected_token_count": fixtures["read"]["expected_token_count"],
                "token_count_matches": r["prompt_tok"] == fixtures["read"]["expected_token_count"],
                "prompt_file": fixtures["read"]["prompt_file"],
            })
            results.append(r)
            print(json.dumps({k: r.get(k) for k in (
                "kind", "task", "config_name", "rc", "wall_s", "load_internal_s",
                "requested_chunk", "actual_chunk", "auto_chunk_fallback", "prompt_tok",
                "pp_s", "pp_tps", "tg_tok", "tg_s", "tg_tps", "first_token_latency_s",
                "phase_transition_ms", "total_request_s", "vram_peak_gib", "max_rss_gib",
                "found", "token_count_matches")}, ensure_ascii=False), flush=True)
            (out_dir / f"results_{args.what}.json").write_text(
                json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    out_path = out_dir / f"results_{args.what}.json"
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {out_path}", flush=True)
    return 0 if all(r["rc"] == 0 for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
