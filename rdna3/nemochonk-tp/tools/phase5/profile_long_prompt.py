#!/usr/bin/env python3
"""Capture bounded rocprofv3 kernel+copy traces for real long-prompt workloads.

Examples (on the Linux server):
  python profile_long_prompt.py hamburg --config original
  python profile_long_prompt.py hamburg --config fastest
  python profile_long_prompt.py synthetic28650 --config chunk16384

Each invocation is an isolated CLI process; production services are not touched.
"""

from __future__ import annotations

import argparse
import hashlib
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import krater_local_probe as probe
from krater_fixtures import load_fixtures


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("hamburg", "synthetic28650"))
    parser.add_argument("--config", default="original")
    parser.add_argument("--bin", type=Path, default=probe.REF_BIN)
    parser.add_argument("--out-dir", type=Path, default=probe.BUILD / "results-opt/phase5/profiles")
    parser.add_argument("--tag", help="output tag (default task_config)")
    parser.add_argument("--timeout", type=float, default=600.0)
    args = parser.parse_args()
    cfg = dict(probe.READ_CONFIGS[args.config])
    if args.task == "synthetic28650":
        cfg["ctx"] = 32768
    tag = args.tag or f"{args.task}_{args.config}"
    run_dir = args.out_dir / tag
    run_dir.mkdir(parents=True, exist_ok=True)
    exe = args.bin.resolve(strict=True)
    cmd = [
        str(exe), "--model", str(probe.MODEL), "--gen", "1" if args.task == "synthetic28650" else "16",
        "--gpus", "2", "--tp", "2", "--ctx", str(cfg["ctx"]), "--chunk", str(cfg["chunk"]),
        "--mtp", "0", "--cuda-graph", "0", "--cpu-threads", "32",
        "--reasoning", "low", "--temp", "0", "--top-p", "1.0", "--kv", "bf16",
        "--expert-profile", str(probe.PROFILE),
    ]
    if args.task == "synthetic28650":
        cmd += ["--bench", "--pp", "28650", "--tg", "0", "--repeats", "1"]
    else:
        fixtures = load_fixtures()
        cmd += ["--chat", fixtures["read"]["prompt"]]
    env = probe.selected_env(cfg, None, 1)
    rocprof = "/opt/rocm/bin/rocprofv3"
    rp_cmd = [
        rocprof, "--kernel-trace", "--memory-copy-trace", "--output-format", "csv",
        "--output-directory", str(run_dir), "-o", "trace", "--", *cmd,
    ]
    meta = {
        "task": args.task, "config": args.config, "config_values": cfg,
        "binary": str(exe), "binary_sha256": sha256_file(exe),
        "env": {k: v for k, v in env.items() if k.startswith(("STRATA_NC_", "HIP_VISIBLE", "GPU_MAX", "LD_LIBRARY"))},
    }
    (run_dir / "command.json").write_text(__import__("json").dumps(meta, indent=2) + "\n", encoding="utf-8")
    with (run_dir / "run.out").open("wb") as out, (run_dir / "run.err").open("wb") as err:
        try:
            proc = subprocess.run(rp_cmd, env=env, stdout=out, stderr=err, timeout=args.timeout)
            rc = proc.returncode
        except subprocess.TimeoutExpired:
            rc = 124
    print(f"rc={rc} dir={run_dir}")
    return 0 if rc == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
