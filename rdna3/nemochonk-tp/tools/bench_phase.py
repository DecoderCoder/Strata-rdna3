#!/usr/bin/env python3
"""Compare serial and overlapped TP2 expert reloads with the same model and profile."""

import argparse
import hashlib
import os
from pathlib import Path
import re
import statistics
import struct
import subprocess
import tempfile

PROMPT = (
    "Write an original short story about a lighthouse keeper who discovers a hidden "
    "garden beneath the island. Focus on sensory detail, the keeper's character, and "
    "a quiet turning point. Aim for a complete narrative arc with a satisfying ending."
)


def logit_digest(path, steps):
    """Reject missing steps, ranks, or incomplete shards even if both captures match."""
    data = path.read_bytes()
    if not data.startswith(b"NCLOGIT1"):
        raise ValueError(f"{path}: missing logit header")
    off = 8
    prompt_tokens = None
    for step in range(steps):
        for rank in (0, 1):
            if off + 20 > len(data):
                raise ValueError(f"{path}: missing step {step}, rank {rank}")
            i, r, width, pos, chunk = struct.unpack_from("<5I", data, off)
            if (i, r, width) != (step, rank, 131072) or not chunk:
                raise ValueError(f"{path}: unexpected shard at step {step}, rank {rank}")
            if prompt_tokens is None:
                prompt_tokens = chunk
            if pos != prompt_tokens + step - 1 or chunk != (prompt_tokens if step == 0 else 1):
                raise ValueError(f"{path}: wrong position or chunk at step {step}, rank {rank}")
            off += 20 + 4 * width
    if off != len(data):
        raise ValueError(f"{path}: truncated or extra logit data")
    return hashlib.sha256(data).hexdigest()


def parse_log(log, fast, steps, reverse):
    if not re.search(r"spill tier: profile=.* \(loaded\)", log) or "policy decayed-LFU" not in log:
        raise ValueError("Missing mixed expert profile or Krater policy")
    times = re.findall(r"prefill->decode resident: total_ms=([\d.]+).*?extend_bytes=(\d+) reload_bytes=(\d+)", log)
    copies = re.findall(r"fast_reload=(\d+) copies=(\d+)", log)
    count = 1 + (steps - 2) // reverse if reverse else 1
    if len(times) != count or len(copies) != count or any(int(f) != fast for f, _ in copies):
        raise ValueError("Unexpected number or type of reloads")
    if any(int(c) <= 0 for _, c in copies):
        raise ValueError("No expert copies submitted")
    geometry = {(int(extension), int(reload)) for _, extension, reload in times}
    if len(geometry) != 1 or any(n <= 0 for n in next(iter(geometry))):
        raise ValueError(f"Inconsistent reload geometry: {geometry}")
    m = re.search(r"tg: (\d+) tok in [\d.]+s \(([\d.]+) tok/s\)", log)
    if not m or int(m[1]) != steps:
        raise ValueError(f"Expected {steps} generated tokens")
    return next(iter(geometry)), [float(t) for t, _, _ in times], float(m[2])


def run(args, work, fast, verify):
    steps = 12 if verify else 1024
    reverse = 4 if verify else 0
    capture = work / f"{fast}.logits"
    env = {k: v for k, v in os.environ.items() if not k.startswith("STRATA_NC_")}
    env.update(HIP_VISIBLE_DEVICES="0,1", GPU_MAX_HW_QUEUES="8", STRATA_NO_ARENA_THP="1",
               STRATA_NC_DENSE_Q8="1", STRATA_NC_DENSE_Q4="1",
               STRATA_NC_TP_SPILL="72", STRATA_NC_TP_SPILL_STAGE="16",
               STRATA_NC_SPILL_DECODE_RING="1", STRATA_NC_TP_PHASE_RESIDENT="1",
               STRATA_NC_TP_PHASE_POLICY="krater", STRATA_NC_TP_FAST_RELOAD=str(fast),
               STRATA_NC_DETERMINISTIC_VALIDATE=str(int(verify)),
               STRATA_NC_ENABLE_LOGIT_CAPTURE=str(int(verify)),
               STRATA_NC_TP_PHASE_TEST_REVERSE_AFTER=str(reverse))
    if verify:
        env["STRATA_NC_LOGIT_CAPTURE_PATH"] = str(capture)
    cmd = [args.exe, "--model", args.model, "--expert-profile", args.profile,
           "--gpus", "2", "--tp", "2", "--mtp", "0", "--cuda-graph", "0",
           "--ctx", "32768", "--chunk", "16384", "--kv", "bf16", "--cpu-threads", "32",
           "--temp", "0", "--reasoning", "low", "--chat", PROMPT, "--gen", str(steps)]
    proc = subprocess.run(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                          text=True, errors="replace", timeout=600)
    if proc.returncode:
        raise RuntimeError(proc.stderr[-2000:])
    result = parse_log(proc.stderr, fast, steps, reverse)
    print(f"fast={fast} steps={steps} bytes={result[0]} reload_ms={result[1]} tg={result[2]}", flush=True)
    return result, logit_digest(capture, steps) if verify else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exe", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("--profile", type=Path, default=Path(__file__).parent / "nemochonk.eprof.mixed")
    parser.add_argument("--pairs", type=int, default=3, help="timed A/B pairs after validation (0 for parity only)")
    args = parser.parse_args()
    if args.pairs < 0:
        parser.error("--pairs must be nonnegative")
    args.exe = args.exe.resolve(strict=True)
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        reference, expected = run(args, work, 0, True)
        candidate, actual = run(args, work, 1, True)
        if reference[0] != candidate[0] or actual != expected:
            raise ValueError("Reload geometry or deterministic logits differ")
        print(f"12 steps match across two reverse transitions, SHA-256 {actual}")
        timings = [[], []]
        rates = [[], []]
        for pair in range(args.pairs):
            for fast in ((0, 1) if pair % 2 == 0 else (1, 0)):
                (geometry, times, rate), _ = run(args, work, fast, False)
                if geometry != reference[0]:
                    raise ValueError("VRAM budget changed during benchmark")
                timings[fast].extend(times)
                rates[fast].append(rate)
        if args.pairs:
            for fast in (0, 1):
                print(f"fast={fast} median reload_ms={statistics.median(timings[fast]):.3f} "
                      f"median tg={statistics.median(rates[fast]):.2f} tok/s")


if __name__ == "__main__":
    main()
