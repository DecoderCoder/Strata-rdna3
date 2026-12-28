"""CPU regression tests for frozen Krater fixtures and benchmark presets."""

import hashlib
from pathlib import Path
from types import SimpleNamespace

import krater_fixtures as fixtures
import krater_local_probe as probe


def test_frozen_hamburg_metadata_and_legacy_generation():
    manifest = fixtures.load_manifest()
    read = manifest["read"]
    raw = (fixtures.FIXTURE_DIR / "prompts" / "hamburg_prompt.txt").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == read["prompt_sha256"]
    assert read["prompt_sha256"] == "a61a7c4239e4609abb9757cbc5d97e4d7b9889405a9389d33aa172bfcb5544a1"
    assert read["expected_answer"] == "34236"
    assert read["expected_token_count"] == 24287
    legacy = fixtures.generate_legacy()
    assert legacy["read"]["prompt"].encode("utf-8") == raw
    assert legacy["read"]["expected_answer"] == read["expected_answer"]


def test_read_fixture_is_independent_of_suite_order():
    loaded = fixtures.load_fixtures()
    assert len(loaded["writes"]) == 6
    assert loaded["read"]["prompt"] == fixtures.load_read_prompt()
    # Reloading the read prompt cannot depend on having generated write prompts.
    assert fixtures.load_read_prompt() == loaded["read"]["prompt"]


def test_original_configuration_is_preserved():
    cfg = probe.READ_CONFIGS["original"]
    assert cfg == {
        "ctx": 32768, "gen": 500, "chunk": 512, "spill": 16, "stage": 10,
        "phase_resident": 0, "phase_policy": None, "fast_reload": None,
        "spill_decode_ring": 1,
    }


def test_chunk_presets_and_fastest_geometry():
    # After the real Hamburg sweep, chunk4096/spill40/stage12 is the fastest
    # reproducible configuration that still passes retrieval; chunk16384 keeps
    # the documented spill72/stage16 geometry.
    fastest = probe.READ_CONFIGS["fastest"]
    assert fastest == probe.READ_CONFIGS["chunk4096"]
    assert fastest["chunk"] == 4096
    assert fastest["spill"] == 40
    assert fastest["stage"] == 12
    assert fastest["phase_resident"] == 1
    assert fastest["phase_policy"] == "krater"
    assert fastest["fast_reload"] == 1
    c16 = probe.READ_CONFIGS["chunk16384"]
    assert (c16["chunk"], c16["spill"], c16["stage"]) == (16384, 72, 16)
    for name, cfg in probe.READ_CONFIGS.items():
        assert 8 <= cfg["stage"] <= cfg["spill"], name
        assert cfg["ctx"] == 32768, name
        assert cfg["gen"] == 500, name
    for name in ("chunk1024", "chunk2048", "chunk4096", "chunk8192", "chunk16384"):
        assert name in probe.READ_CONFIGS
        assert probe.READ_CONFIGS[name]["phase_resident"] == 1


def test_cli_overrides_without_editing_source():
    args = SimpleNamespace(
        ctx=None, gen=32, chunk=8192, spill=50, stage=12, phase_resident=0,
        phase_policy=None, fast_reload=None, spill_decode_ring=None,
    )
    cfg = probe.resolve_read_cfg("original", args)
    assert cfg["gen"] == 32
    assert cfg["chunk"] == 8192
    assert cfg["spill"] == 50
    assert cfg["stage"] == 12
    assert cfg["phase_resident"] == 0
    # No GPU is needed for this configuration-resolution check.
    assert Path(probe.__file__).name == "krater_local_probe.py"
