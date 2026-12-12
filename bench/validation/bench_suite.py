#!/usr/bin/env python3
"""Comprehensive benchmark suite for the Strata forks. Drives the real serve HTTP API.
Context ladder, NL + coding workloads, greedy identical sampling, >=3 iterations (median),
cold-prefill vs prompt-cache-reuse separated, streaming TTFT, engine throughput timings,
spec acceptance / expert residency / KV hit / PCIe parsed from the engine log, RAM/VRAM sampled.
Runs ON the server. Usage: bench_suite.py --config NAME [--contexts 4096,16384,...] [--iters 3] [--workloads nl,code]
"""
import argparse, json, os, random, re, statistics, subprocess, sys, time, urllib.request, urllib.error
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PORT = 8099
KEY = "dev-test-key"
VOCAB = ("river stone market lantern copper winter garden signal harbor needle orbit velvet canyon ember "
         "ledger quartz meadow anchor violet thunder").split()
CODE = ("def compute(values):\n    total = 0\n    for v in values:\n        if v > 0:\n"
        "            total += v * v\n    return total\n\n")

def http(path, data=None, timeout=3600, stream=False):
    hdr = {"Content-Type": "application/json", "Authorization": "Bearer " + KEY}
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}",
                                 data=json.dumps(data).encode() if data is not None else None, headers=hdr)
    return urllib.request.urlopen(req, timeout=timeout)

def wait_ready(timeout=1200):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with http("/v1/models", timeout=5) as r:
                if r.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(3)
    return False

def make_prompt(workload, target_tokens, seed):
    rng = random.Random(seed)
    if workload == "nl":
        words = max(16, int(target_tokens / 1.05))
        body = " ".join(rng.choice(VOCAB) for _ in range(words))
        return (f"Document {seed}: here is a list of words.\n{body}\n\n"
                "Summarize what kinds of words appear in the list, in five sentences.")
    else:
        reps = max(2, int(target_tokens / 24))
        body = "".join(f"# module {seed} block {i}\n{CODE}" for i in range(reps))
        return (f"Source file {seed}:\n{body}\n\n"
                "Explain what the compute function does and list any bugs, in five sentences.")

def stream_request(prompt, max_tokens):
    """Greedy streaming request: returns (ttft, full_response_json)."""
    data = {"messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens,
            "temperature": 0, "stream": True, "chat_template_kwargs": {"enable_thinking": False}}
    hdr = {"Content-Type": "application/json", "Authorization": "Bearer " + KEY}
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions",
                                 data=json.dumps(data).encode(), headers=hdr)
    t0 = time.time(); ttft = None; last = None; text = []
    with urllib.request.urlopen(req, timeout=3600) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            try:
                obj = json.loads(payload)
            except Exception:
                continue
            last = obj
            delta = obj.get("choices", [{}])[0].get("delta", {})
            if delta.get("content"):
                if ttft is None:
                    ttft = time.time() - t0
                text.append(delta["content"])
    return ttft, last, "".join(text)

def sample_resources():
    out = {}
    try:
        mem = subprocess.run(["free", "-m"], capture_output=True, text=True, timeout=10).stdout
        for ln in mem.splitlines():
            if ln.startswith("Mem:"):
                p = ln.split(); out["ram_used_mib"] = int(p[2]); out["ram_avail_mib"] = int(p[6])
    except Exception:
        pass
    try:
        smi = subprocess.run(["rocm-smi", "--showmemuse"], capture_output=True, text=True, timeout=15).stdout
        vram = re.findall(r"VRAM%.*?(\d+)", smi)
        out["vram_pct"] = [int(x) for x in vram][:2]
    except Exception:
        pass
    return out

def parse_engine_log(logpath, since_marker):
    """Parse spec acceptance / expert hit / KV hit / PCIe from engine log lines after a marker."""
    res = {}
    try:
        txt = Path(logpath).read_text(errors="replace")
    except Exception:
        return res
    tail = txt[txt.rfind("strata serve: prompt"):] if "strata serve: prompt" in txt else txt[-8000:]
    m = re.findall(r"drafts accepted (\d+) of (\d+)", tail)
    if m:
        a, b = m[-1]; res["spec_accepted"] = int(a); res["spec_total"] = int(b)
        res["spec_rate"] = round(int(a)/max(1,int(b)), 3)
    m = re.search(r"expert cache hit rate: ([\d.]+)%", tail)
    if m: res["expert_hit_pct"] = float(m.group(1))
    m = re.search(r"KV streaming: ([\d.]+)% of (\d+) block reads hit VRAM, ([\d.]+) MiB read from RAM", tail)
    if m: res["kv_hit_pct"] = float(m.group(1)); res["kv_ram_mib"] = float(m.group(3))
    m = re.search(r"(\d+) more read by the GPU over PCIe", tail)
    if m: res["pcie_experts"] = int(m.group(1))
    m = re.search(r"prompt (\d+) tokens = (\d+) reused \+ (\d+) read in ([\d.]+) ms \(([\d.]+) tok/s\), (\d+) generated in ([\d.]+) ms \(([\d.]+) tok/s\)", tail)
    if m:
        res["prompt_n"] = int(m.group(1)); res["reused"] = int(m.group(2)); res["read"] = int(m.group(3))
        res["prefill_tps"] = float(m.group(5)); res["decode_tps"] = float(m.group(8))
    return res

def run_one(workload, target, seed, max_tokens, logpath, reuse=False, prev_prompt=None):
    prompt = prev_prompt if reuse else make_prompt(workload, target, seed)
    marker = time.time()
    ttft, resp, text = stream_request(prompt, max_tokens)
    time.sleep(0.5)
    eng = parse_engine_log(logpath, marker)
    res = sample_resources()
    usage = (resp or {}).get("usage", {})
    row = {"workload": workload, "target": target, "seed": seed, "reuse": reuse,
           "ttft_s": round(ttft, 3) if ttft else None,
           "prompt_n": eng.get("prompt_n", usage.get("prompt_tokens")),
           "reused": eng.get("reused", 0),
           "prefill_tps": eng.get("prefill_tps"), "decode_tps": eng.get("decode_tps"),
           "spec_rate": eng.get("spec_rate"), "expert_hit_pct": eng.get("expert_hit_pct"),
           "kv_hit_pct": eng.get("kv_hit_pct"), "kv_ram_mib": eng.get("kv_ram_mib"),
           "pcie_experts": eng.get("pcie_experts"),
           "completion_tokens": usage.get("completion_tokens"),
           "ram_used_mib": res.get("ram_used_mib"), "ram_avail_mib": res.get("ram_avail_mib"),
           "vram_pct": res.get("vram_pct"),
           "text_head": text[:80], "nan": ("nan" in text.lower() or not text)}
    return row, prompt

def median_rows(rows):
    out = {}
    for k in ["ttft_s","prefill_tps","decode_tps","spec_rate","expert_hit_pct","kv_hit_pct","prompt_n","reused","ram_used_mib","kv_ram_mib","pcie_experts"]:
        vals = [r[k] for r in rows if r.get(k) is not None]
        out[k] = round(statistics.median(vals), 3) if vals else None
    out["n"] = len(rows)
    out["nan_any"] = any(r.get("nan") for r in rows)
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--contexts", default="4096,16384,32768,65536,131072,262144,524288,1048576")
    ap.add_argument("--iters", type=int, default=3)
    ap.add_argument("--workloads", default="nl,code")
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--out", default=None)
    ap.add_argument("--max-ctx", type=int, default=1048576)
    a = ap.parse_args()
    cfg = json.loads((ROOT/"data/configs"/f"{a.config}.json").read_text())
    logpath = cfg["log"]
    contexts = [int(x) for x in a.contexts.split(",") if int(x) <= a.max_ctx]
    workloads = a.workloads.split(",")
    print(f"config={a.config} contexts={contexts} iters={a.iters} workloads={workloads}", flush=True)
    if not wait_ready():
        print("SERVER NOT READY", flush=True); sys.exit(1)
    print("ready", flush=True)
    results = {"config": a.config, "max_ctx": a.max_ctx, "iters": a.iters, "runs": []}
    for wl in workloads:
        for target in contexts:
            eff = min(target, a.max_ctx - a.max_tokens - 64)   # leave room for the generated tokens
            cold_rows = []; reuse_rows = []; last_prompt = None
            # warmup: touch the experts so the timed cold-prefill iters run with a warm expert file cache
            # (cold-prefill = fresh prompt / no prompt-cache reuse; steady-state expert residency)
            try:
                run_one(wl, eff, 999999, 8, logpath, reuse=False)
            except Exception:
                pass
            for it in range(a.iters):
                seed = hash((a.config, wl, target, it)) % 100000
                row, prompt = run_one(wl, eff, seed, a.max_tokens, logpath, reuse=False)
                cold_rows.append(row); last_prompt = prompt
                print(f"  cold {wl} {target} it{it}: prompt_n={row['prompt_n']} prefill={row['prefill_tps']} decode={row['decode_tps']} ttft={row['ttft_s']} spec={row['spec_rate']} nan={row['nan']}", flush=True)
            # cache reuse: re-send the last prompt (conversation cache should reuse it)
            for it in range(a.iters):
                row, _ = run_one(wl, eff, 0, a.max_tokens, logpath, reuse=True, prev_prompt=last_prompt)
                reuse_rows.append(row)
                print(f"  reuse {wl} {target} it{it}: reused={row['reused']} ttft={row['ttft_s']} decode={row['decode_tps']}", flush=True)
            results["runs"].append({"workload": wl, "target": target,
                                    "cold": median_rows(cold_rows), "reuse": median_rows(reuse_rows),
                                    "cold_raw": cold_rows, "reuse_raw": reuse_rows})
            (ROOT/"logs"/f"suite-{a.config}.json").write_text(json.dumps(results, indent=1))
    out = a.out or str(ROOT/"logs"/f"suite-{a.config}.json")
    Path(out).write_text(json.dumps(results, indent=1))
    print("WROTE", out, flush=True)

if __name__ == "__main__":
    main()