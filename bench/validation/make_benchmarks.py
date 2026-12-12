#!/usr/bin/env python3
"""Generate BENCHMARKS.md from the suite-*.json and correctness-*.json results."""
import json, statistics
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
LOGS = ROOT/"logs"

FORKS = [
    ("bench-baseline-q8-1m", "Original Strata-rdna3 (Q8, TP2+DFlash2)"),
    ("bench-mod-q8-1m", "Modified Strata-rdna3 (Q8, TP2+DFlash2)"),
    ("bench-mod-bf16-1m", "Modified Strata-rdna3 (BF16 dense, TP2+DFlash2)"),
    ("bench-mod-f16-1m", "Modified Strata-rdna3 (F16 dense, TP2+DFlash2)"),
    ("bench-jordan-1m", "Jordan Strata-Qwen4 (UD-Q8_K_XL, MTP+layer-split)"),
]
CTX = [4096,16384,32768,65536,131072,262144,524288,1048576]
def clabel(n): return f"{n//1024}K" if n < 1048576 else "1M"

def load(cfg):
    p = LOGS/f"suite-{cfg}.json"
    if not p.exists(): return None
    return json.loads(p.read_text())

def get_run(data, wl, target):
    if not data: return None
    for r in data["runs"]:
        if r["workload"]==wl and r["target"]==target: return r
    return None

def fmt(v, nd=1):
    return "—" if v is None else (f"{v:.{nd}f}" if isinstance(v,(int,float)) else str(v))

def main():
    data = {cfg: load(cfg) for cfg,_ in FORKS}
    lines = ["# Strata-rdna3 — Comprehensive Validation & Benchmarks", "",
             "Dual AMD RX 7900 XTX (gfx1100), Threadripper 3970X, 64 GB RAM, ROCm. Qwen4-35B-A3B class (q4_lite geometry).",
             "Greedy sampling (temperature 0), 64 generated tokens, 3 iterations per point (median). Cold = fresh prompt;",
             "reuse = same prompt re-sent (conversation/prompt cache). NL and coding workloads. See `bench/validation/` for the harness.", "",
             "## Configurations (differences documented)", "",
             "| Fork | Drafting | Parallelism | Dense | KV | Notes |",
             "|---|---|---|---|---|---|",
             "| Original Strata-rdna3 | DFlash2 spec8 | TP2 | Q8_0 | int8, resident 65536 | baseline c3869ba7 |",
             "| Modified Q8 | DFlash2 spec8 | TP2 | Q8_0 | int8, resident 65536 | branch HEAD |",
             "| Modified BF16 | DFlash2 spec8 | TP2 | BF16 native | int8, resident 65536 | auto HC_Q8/PF_GEMM |",
             "| Modified F16 | DFlash2 spec8 | TP2 | F16 native | int8, resident 65536 | auto HC_Q8/PF_GEMM |",
             "| Jordan Strata-Qwen4 | MTP spec3 | layer-split auto | Q8_0 (UD-Q8_K_XL) | int8, resident 65536 | HC_Q8=0, pipeline-windows 2 |",
             "",
             "All 1M runs use `--resident-budget-gib` (24 modified/baseline, 32 Jordan) to bound the RAM expert copy.",
             "Jordan's optimal dual config uses MTP + layer-split (not DFlash2/TP); Strata-rdna3 keeps TP2 (no layer-split substitution).", ""]
    for wl in ["nl","code"]:
        lines += [f"## {'Natural language' if wl=='nl' else 'Coding'} workload — cold prefill", "",
                  "| Context | " + " | ".join(f"{name} prefill tok/s" for _,name in FORKS) + " |",
                  "|---|" + "---|"*len(FORKS)]
        for c in CTX:
            row = [clabel(c)]
            for cfg,_ in FORKS:
                r = get_run(data[cfg], wl, c)
                row.append(fmt(r["cold"]["prefill_tps"]) if r else "—")
            lines.append("| " + " | ".join(row) + " |")
        lines += ["", f"### {wl} — decode throughput (cold)", "",
                  "| Context | " + " | ".join(f"{name} decode tok/s" for _,name in FORKS) + " |",
                  "|---|" + "---|"*len(FORKS)]
        for c in CTX:
            row = [clabel(c)]
            for cfg,_ in FORKS:
                r = get_run(data[cfg], wl, c)
                row.append(fmt(r["cold"]["decode_tps"]) if r else "—")
            lines.append("| " + " | ".join(row) + " |")
        lines += ["", f"### {wl} — TTFT cold / cache-reuse (s)", "",
                  "| Context | " + " | ".join(f"{name} cold/reuse" for _,name in FORKS) + " |",
                  "|---|" + "---|"*len(FORKS)]
        for c in CTX:
            row = [clabel(c)]
            for cfg,_ in FORKS:
                r = get_run(data[cfg], wl, c)
                row.append(f"{fmt(r['cold']['ttft_s'],2)}/{fmt(r['reuse']['ttft_s'],3)}" if r else "—")
            lines.append("| " + " | ".join(row) + " |")
        lines.append("")
    # spec acceptance + resources at 256K
    lines += ["## Speculative acceptance, expert residency, KV hit, RAM (256K, nl, cold)", "",
              "| Fork | spec accept | expert hit % | KV hit % | KV RAM MiB | RAM used MiB | PCIe experts |",
              "|---|---|---|---|---|---|---|"]
    for cfg,name in FORKS:
        r = get_run(data[cfg], "nl", 262144)
        if r:
            c=r["cold"]
            lines.append(f"| {name} | {fmt(c['spec_rate'],3)} | {fmt(c['expert_hit_pct'])} | {fmt(c['kv_hit_pct'])} | {fmt(c['kv_ram_mib'])} | {fmt(c['ram_used_mib'],0)} | {fmt(c['pcie_experts'],0)} |")
        else:
            lines.append(f"| {name} | — | — | — | — | — | — |")
    lines.append("")
    # % improvement modified Q8 vs baseline
    lines += ["## Modified Q8 vs Original baseline (% change, nl cold prefill)", "",
              "| Context | baseline | modified | % change |", "|---|---|---|---|"]
    for c in CTX:
        b = get_run(data["bench-baseline-q8-1m"],"nl",c); m = get_run(data["bench-mod-q8-1m"],"nl",c)
        if b and m and b["cold"]["prefill_tps"] and m["cold"]["prefill_tps"]:
            bv=b["cold"]["prefill_tps"]; mv=m["cold"]["prefill_tps"]
            lines.append(f"| {clabel(c)} | {bv:.1f} | {mv:.1f} | {100*(mv-bv)/bv:+.1f}% |")
        else:
            lines.append(f"| {clabel(c)} | — | — | — |")
    lines.append("")
    # correctness
    lines += ["## Correctness", "", "| Fork | needle pass | multi-turn pass | tool call | reasoning | greedy NaN |",
              "|---|---|---|---|---|---|"]
    for cfg,name in FORKS:
        p = LOGS/f"correctness-{cfg.replace('-1m','-512k')}.json"
        if p.exists():
            d=json.loads(p.read_text())
            nan = any("nan" in (g.get("text") or "").lower() or not g.get("text") for g in d.get("greedy",[]))
            lines.append(f"| {name} | {d.get('needle',{}).get('pass')} | {d.get('multiturn',{}).get('pass')} | {d.get('tool',{}).get('pass')} | {d.get('reasoning',{}).get('text','')[:20]!r} | {nan} |")
        else:
            lines.append(f"| {name} | — | — | — | — | — |")
    lines += ["", "## Limitations", "",
              "- Jordan uses MTP + layer-split (its optimal dual config); not directly comparable to DFlash2/TP drafting numbers.",
              "- 1M cold prefill is bounded-budget (file-tier expert reads); full-arena prefill is faster but needs more free RAM.",
              "- BF16/F16 dense disables the FP16 PF GEMM (BF16-precise activations overflow its FP16 input range at long context).",
              "- F16 dense validated via BF16->F16 trunk conversion (max abs error 2.98e-8, exact for in-range weights).", ""]
    (ROOT/"BENCHMARKS.md").write_text("\n".join(lines))
    print("wrote BENCHMARKS.md")

if __name__ == "__main__":
    main()