#!/usr/bin/env python3
"""Test-only helper: warm NemoChonk model files into Linux page cache, or evict them.

This does not copy files, mount tmpfs, change engine defaults, or reserve RAM. It simply asks
the kernel to cache the GGUF files. Normal filesystem reads then come from RAM on the next
load, provided the kernel has not reclaimed those pages under memory pressure.
"""
import argparse
import os
import sys
import time

DEFAULT_MODEL_DIR = "/home/decode/AI/models/NemoChonk-Nano-95B-A7B-Preview-Uncensored-GGUF/MXFP4_MOE"
CHUNK = 64 << 20


def model_files(paths):
    out = []
    for p in paths:
        if os.path.isdir(p):
            for root, _, files in os.walk(p):
                for name in sorted(files):
                    if name.lower().endswith((".gguf", ".safetensors", ".strata")):
                        out.append(os.path.join(root, name))
        else:
            out.append(p)
    return sorted(set(out))


def evict(files):
    total = 0
    for path in files:
        fd = os.open(path, os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            total += os.fstat(fd).st_size
        finally:
            os.close(fd)
    return total


def preload(files):
    total = 0
    for path in files:
        size = os.path.getsize(path)
        fd = os.open(path, os.O_RDONLY)
        try:
            # Ask for async readahead, then read sequentially to make caching deterministic.
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_WILLNEED)
            while True:
                b = os.read(fd, CHUNK)
                if not b:
                    break
                total += len(b)
        finally:
            os.close(fd)
        print(f"  {size / 1e9:7.2f} GB  {path}", flush=True)
    return total


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("paths", nargs="*", default=[DEFAULT_MODEL_DIR])
    ap.add_argument("--evict", action="store_true", help="tell Linux to drop clean cached pages for these files")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()
    files = model_files(args.paths or [DEFAULT_MODEL_DIR])
    if not files:
        print("no model files found", file=sys.stderr)
        return 2
    t0 = time.monotonic()
    if args.evict:
        n = evict(files)
        action = "evicted"
    else:
        n = preload(files)
        action = "warmed"
    dt = time.monotonic() - t0
    if not args.quiet:
        print(f"{action} {len(files)} file(s), {n / 1e9:.2f} GB in {dt:.2f}s ({n / 1e9 / max(dt, 1e-9):.2f} GB/s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
