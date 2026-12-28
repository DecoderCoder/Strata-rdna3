#!/usr/bin/env python3
"""Frozen Krater-compatible fixtures for NemoChonk benchmarks.

The original probe consumed one shared ``random`` stream: running the read task
alone produced a different prompt than running the full suite.  This module
freezes the legacy Phase 4 prompt bytes and exposes each fixture independently.

``python krater_fixtures.py --verify`` checks the frozen bytes against the
legacy seed 4242 generator.  ``--freeze`` rewrites the fixture files from that
generator (only needed when deliberately changing the frozen benchmark).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from pathlib import Path

FIXTURE_DIR = Path(__file__).resolve().parent / "fixtures" / "krater"
PROMPT_DIR = FIXTURE_DIR / "prompts"
SOURCE_DIR = FIXTURE_DIR / "source"
SOURCE_FILES = ("dflash2_vocab_map.hpp", "session_engine.cpp", "batch_round.cpp", "protocol.cpp")
READ_FILES = ("session_engine.cpp", "batch_round.cpp", "protocol.cpp")
READ_CHARS = 25000
LEGACY_SEED = 4242
EXPECTED_READ_TOKENS = 24287

TASKS = (
    ("reasoning 1", "Our REST API sometimes returns duplicate orders when a client retries a POST. Explain the likely causes and design a fix with idempotency keys, including the database schema.", True),
    ("reasoning 2", "A Python asyncio worker pool hangs on shutdown about once in 50 runs. List the probable reasons in order of likelihood and show a corrected implementation.", True),
    ("new code", "Write a complete C++20 thread pool with futures, work stealing and graceful shutdown. Code only.", False),
    ("edit a file", "Rename the main class in this file to DraftVocabMap and return the complete file, nothing else.\n```cpp\n{code}\n```", False),
    ("json", "Generate 25 fictional customers as a JSON array with id, name, address (street, zip, city) and orders (item, quantity, price). JSON only.", False),
    ("prose", "Write a factual essay about the history of the printing press.", False),
)


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name).strip("_")


def _read_source_snapshot(source_dir: Path = SOURCE_DIR) -> dict[str, str]:
    return {name: (source_dir / name).read_text(encoding="utf-8") for name in SOURCE_FILES}


def generate_legacy(seed: int = LEGACY_SEED, source_dir: Path = SOURCE_DIR) -> dict:
    """Reproduce the legacy single-stream fixture generator exactly."""
    sources = _read_source_snapshot(source_dir)
    rng = random.Random(seed)
    writes = []
    for name, template, thinking in TASKS:
        if name == "edit a file":
            full = template.format(code=sources["dflash2_vocab_map.hpp"][:4500])
        else:
            full = f"{template}\n(run {rng.random()})"
        writes.append({"name": name, "tag": "write_" + slug(name), "thinking": thinking, "prompt": full})
    source = "".join(sources[name] for name in READ_FILES) * 6
    half = int(READ_CHARS * 1.9)
    # Original order: draw the code before formatting the run prefix.
    code = rng.randint(10000, 99999)
    run_prefix = rng.random()
    read_prompt = (
        f"Run {run_prefix}.\n{source[:half]}\n"
        f"// The storage code of Hamburg is {code}.\n{source[half:2 * half]}\n\n"
        "What is the storage code of Hamburg? Answer with the number only."
    )
    return {
        "legacy_seed": seed,
        "writes": writes,
        "read": {
            "name": "25k retrieval",
            "tag": "read_25k",
            "prompt": read_prompt,
            "expected_answer": str(code),
            "expected_answer_int": code,
            "run_prefix": run_prefix,
            "half_chars": half,
            "read_chars": READ_CHARS,
            "source_files": list(READ_FILES),
            "source_sha256": {name: _sha256(sources[name].encode("utf-8")) for name in READ_FILES},
            "expected_token_count": EXPECTED_READ_TOKENS,
        },
    }


def freeze(out_dir: Path = FIXTURE_DIR) -> dict:
    """Write frozen prompts and metadata; returns the manifest."""
    data = generate_legacy(source_dir=out_dir / "source")
    prompts = out_dir / "prompts"
    prompts.mkdir(parents=True, exist_ok=True)
    manifest = {
        "schema": 1,
        "legacy_seed": data["legacy_seed"],
        "generation": "legacy seed stream frozen; each fixture loaded independently",
        "read": {},
        "writes": [],
    }
    read = data["read"]
    read_bytes = read["prompt"].encode("utf-8")
    (prompts / "hamburg_prompt.txt").write_bytes(read_bytes)
    manifest["read"] = {
        "name": read["name"],
        "tag": read["tag"],
        "prompt_file": "prompts/hamburg_prompt.txt",
        "prompt_sha256": _sha256(read_bytes),
        "prompt_bytes": len(read_bytes),
        "prompt_chars": len(read["prompt"]),
        "expected_answer": read["expected_answer"],
        "expected_token_count": read["expected_token_count"],
        "run_prefix": read["run_prefix"],
        "half_chars": read["half_chars"],
        "read_chars": read["read_chars"],
        "source_files": read["source_files"],
        "source_sha256": read["source_sha256"],
    }
    for item in data["writes"]:
        raw = item["prompt"].encode("utf-8")
        filename = f"prompts/{item['tag']}.txt"
        (prompts / Path(filename).name).write_bytes(raw)
        manifest["writes"].append({
            "name": item["name"],
            "tag": item["tag"],
            "thinking": item["thinking"],
            "prompt_file": filename,
            "prompt_sha256": _sha256(raw),
            "prompt_bytes": len(raw),
        })
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def load_manifest(fixture_dir: Path = FIXTURE_DIR) -> dict:
    return json.loads((fixture_dir / "manifest.json").read_text(encoding="utf-8"))


def load_read_prompt(fixture_dir: Path = FIXTURE_DIR) -> str:
    raw = (fixture_dir / "prompts" / "hamburg_prompt.txt").read_bytes()
    # Use the committed bytes directly; verification is a separate test.
    return raw.decode("utf-8")


def load_fixtures(fixture_dir: Path = FIXTURE_DIR) -> dict:
    manifest = load_manifest(fixture_dir)
    writes = []
    for item in manifest["writes"]:
        prompt = (fixture_dir / item["prompt_file"]).read_text(encoding="utf-8")
        writes.append({**item, "prompt": prompt})
    read = dict(manifest["read"])
    read["prompt"] = load_read_prompt(fixture_dir)
    return {"manifest": manifest, "writes": writes, "read": read}


def verify(fixture_dir: Path = FIXTURE_DIR) -> None:
    manifest = load_manifest(fixture_dir)
    fresh = generate_legacy(seed=manifest["legacy_seed"], source_dir=fixture_dir / "source")
    if fresh["read"]["prompt"].encode("utf-8") != (fixture_dir / "prompts" / "hamburg_prompt.txt").read_bytes():
        raise ValueError("frozen Hamburg prompt differs from legacy generator")
    if fresh["read"]["expected_answer"] != manifest["read"]["expected_answer"]:
        raise ValueError("frozen expected answer differs from legacy generator")
    for item, new in zip(manifest["writes"], fresh["writes"]):
        if item["prompt_sha256"] != _sha256(new["prompt"].encode("utf-8")):
            raise ValueError(f"frozen write prompt {item['tag']} differs from legacy generator")
    if _sha256((fixture_dir / "prompts" / "hamburg_prompt.txt").read_bytes()) != manifest["read"]["prompt_sha256"]:
        raise ValueError("Hamburg prompt hash mismatch")
    print(json.dumps({
        "hamburg_sha256": manifest["read"]["prompt_sha256"],
        "expected_answer": manifest["read"]["expected_answer"],
        "expected_tokens": manifest["read"]["expected_token_count"],
        "writes": len(manifest["writes"]),
    }, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture-dir", type=Path, default=FIXTURE_DIR)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--verify", action="store_true")
    group.add_argument("--freeze", action="store_true")
    args = parser.parse_args()
    if args.freeze:
        print(json.dumps(freeze(args.fixture_dir), indent=2))
    else:
        verify(args.fixture_dir)


if __name__ == "__main__":
    main()
