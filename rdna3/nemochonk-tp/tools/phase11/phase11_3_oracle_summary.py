#!/usr/bin/env python3
"""Summarize Phase 11.3 oracle round logs (target-only/full/O3)."""
from __future__ import annotations
import argparse, pathlib, re, statistics

ROUND_RE = re.compile(
    r"\[nc-tp\]\[mtp-time\] vlen=(\d+) accepted=(\d+) .*?draft_ms=([\d.]+) "
    r"target_submit_ms=([\d.]+) verify_wait_ms=([\d.]+) "
    r"rollback_refresh_ms=([\d.]+) round_ms=([\d.]+)")
PP_RE = re.compile(r"\[nc\] pp: \d+ tok in [\d.]+s \([\d.]+ tok/s\) \| tg: (\d+) tok in ([\d.]+)s \(([\d.]+) tok/s\)")
MTP_RE = re.compile(r"\[nc\] MTP: accepted=(\d+)/(\d+) \(([\d.]+)%, ([\d.]+) tok/step\)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    a = ap.parse_args()
    d = pathlib.Path(a.dir)
    for p in sorted(d.glob("*.err")):
        txt = p.read_text(errors="replace")
        rounds = ROUND_RE.findall(txt)
        if not rounds:
            continue
        pp = PP_RE.search(txt)
        mtp = MTP_RE.search(txt)
        cols = list(zip(*[list(map(float, r[2:])) for r in rounds]))
        med = [statistics.median(c) for c in cols]
        print(f"{p.stem:24s} n={len(rounds):3d} tok/s={float(pp.group(3)) if pp else 0:7.2f} "
              f"acc={mtp.group(3) if mtp else '-':>5s}% tok/r={mtp.group(4) if mtp else '-':>4s} "
              f"draft={med[0]:.3f} submit={med[1]:.3f} wait={med[2]:.3f} "
              f"roll={med[3]:.3f} round={med[4]:.3f}")


if __name__ == "__main__":
    main()
