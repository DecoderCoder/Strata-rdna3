#!/usr/bin/env python3
"""Run one strict Phase 8 Hamburg configuration with explicit env overrides."""
import argparse
import json
import sys
from pathlib import Path

ROOT = "/home/decode/AI/strata-rdna3"
PHASE7 = Path(ROOT) / "src-nemochonk/rdna3/nemochonk-tp/tools/phase7"
sys.path.insert(0, str(PHASE7))
import bench_phase7 as bp  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default=f"{ROOT}/{bp.BUILD_REL}/strata-nemochonk-pr")
    ap.add_argument("--tag", default="single")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--env", action="append", default=[])
    ap.add_argument("--gen", type=int, default=256)
    ap.add_argument("--ctx", type=int, default=32768)
    ap.add_argument("--chunk", type=int, default=8192)
    ap.add_argument("--spill", type=int, default=46)
    ap.add_argument("--stage", type=int, default=16)
    ap.add_argument("--reasoning", default="high")
    ap.add_argument("--temp", type=float, default=0.0)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--timeout", type=int, default=300)
    a = ap.parse_args()
    extra = {}
    for item in a.env:
        if "=" not in item:
            ap.error(f"--env expects KEY=VALUE: {item}")
        k, v = item.split("=", 1)
        extra[k] = v
    prompt = (Path(ROOT) / bp.FIXTURE_REL).read_text(encoding="utf-8")
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rec = bp.run_once(a.tag, a.bin, extra, prompt, out, a)
    (out / "single.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    ok = rec["rc"] == 0 and rec.get("strict_final_exact_match") and rec.get("reasoning_completed")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
