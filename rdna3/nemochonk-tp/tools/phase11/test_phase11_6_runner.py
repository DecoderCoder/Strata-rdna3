#!/usr/bin/env python3
"""Focused CPU tests for the Phase 11.6 persistent runner."""
import importlib.util
import json
import pathlib
import sys
import tempfile
import unittest

HERE = pathlib.Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("p116", HERE / "phase11_6_experiment.py")
p116 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p116)


class RunnerTests(unittest.TestCase):
    def test_quick_manifest_two_load_groups_and_twelve_requests(self):
        m = p116.build_quick_manifest()
        self.assertEqual(len(m["cases"]), 12)
        self.assertEqual(len({c["config"]["variant"] for c in m["cases"]}), 2)
        self.assertEqual({c["request"]["seed"] for c in m["cases"]}, {42})
        self.assertTrue(all(c["config"]["mtp_gguf"] == p116.STOCK_MTP for c in m["cases"]
                            if c["config"]["variant"] != "off"))
        self.assertTrue(all(c["config"]["mtp_gguf"] is None for c in m["cases"]
                            if c["config"]["variant"] == "off"))

    def test_finalist_frozen_groups_and_prompts(self):
        m = p116.build_finalist_manifest()
        self.assertEqual(m["profile"], "finalist")
        groups = {}
        for c in m["cases"]:
            cfg = c["config"]
            key = (cfg["target"], cfg["variant"], cfg.get("mtp_gguf"),
                   tuple(sorted(cfg.get("extra_env", {}).items())))
            groups.setdefault(key, []).append(c)
        self.assertEqual(len(groups), 7)
        self.assertTrue(all(len(v) == 12 for v in groups.values()))
        self.assertEqual(len(m["cases"]), 7 * 12)
        for c in m["cases"]:
            req = c["request"]
            if req["prompt_kind"] != "ids":
                name = pathlib.Path(req["prompt_path"]).name
                local = HERE / "phase11_6_prompts" / name
                if not local.exists():
                    local = HERE.parent / "fixtures" / "krater" / "prompts" / name
                self.assertTrue(local.exists(), local)
            if req["temp"] > 0:
                self.assertEqual(req["seed"], 43)
        # Both targets present, off has no draft paths, finalist deferral is opt-in.
        targets = {c["config"]["target"] for c in m["cases"]}
        self.assertEqual(targets, {"stock", "uncensored"})
        for c in m["cases"]:
            cfg = c["config"]
            if cfg["variant"] == "off":
                self.assertIsNone(cfg["mtp_gguf"])
                self.assertEqual(cfg["lookup"], 0)
            if "defer" in c["id"]:
                self.assertEqual(cfg["extra_env"].get("STRATA_NC_MTP_DEFER_OFF"), "1")
            else:
                self.assertNotIn("STRATA_NC_MTP_DEFER_OFF", cfg["extra_env"])

    def test_off_spec_omits_draft_paths_and_disables_lookup(self):
        cfg = p116.base_config(target="stock", variant="off")
        args, env, _ = p116.load_spec(cfg)
        self.assertIn("--mtp", args)
        self.assertEqual(args[args.index("--mtp") + 1], "0")
        self.assertNotIn("--mtp-gguf", args)
        self.assertNotIn("--lookup", args)
        self.assertNotIn("STRATA_NC_EAGLE3", env)
        self.assertNotIn("STRATA_NC_MTP_DEFER_OFF", env)

    def test_effective_env_allowlist_excludes_trace(self):
        cfg = p116.base_config(target="stock", mtp_gguf=p116.STOCK_MTP, variant="auto5s", lookup=3)
        _, env, _ = p116.load_spec(cfg)
        self.assertNotIn("STRATA_NC_MTP_POLICY_TRACE", env)
        self.assertNotIn("STRATA_NC_MTP_ROUND_TIMING", env)
        self.assertEqual(env["HIP_VISIBLE_DEVICES"], "0,1")
        self.assertEqual(env["STRATA_NC_EAGLE3"], "1")

    def test_summary_counts_cached_separately_and_excludes_invalid(self):
        with tempfile.TemporaryDirectory() as td:
            rec_new = {"id": "a", "config_id": "c1", "config": {"target": "stock", "variant": "off"},
                       "valid": True, "cached": False, "total_request_ms": 100.0,
                       "decode_tps": 50.0, "consumer_ttft_ms": 10.0,
                       "internal_prefill_ms": 5.0, "engine_decode_ms": 95.0,
                       "mtp_accepted": 0, "mtp_drafted": 0}
            rec_cached = dict(rec_new, id="b", cached=True, new_run=False)
            rec_bad = dict(rec_new, id="bad", valid=False, invalid_reason="silent_load_downgrade")
            s = p116.summarize([rec_new, rec_cached, rec_bad], 12.5, 1, 11.0, td,
                               {"profile": "unit"}, [{"load_s": 2.0}])
            self.assertEqual(s["records_total"], 3)
            self.assertEqual(s["new_runs"], 2)
            self.assertEqual(s["new_valid_runs"], 1)
            self.assertEqual(s["cached_records"], 1)
            self.assertEqual(s["invalid_runs"], 1)
            self.assertEqual(s["suite_elapsed_s"], 12.5)
            self.assertEqual(s["load_count"], 1)

    def test_parse_kv_and_fresh_flags(self):
        kv = p116.parse_kv("fresh=1 reused=0 temp=1.25 seed=42 mtp_policy=auto lookup_steps=0")
        self.assertEqual(kv["fresh"], 1)
        self.assertEqual(kv["reused"], 0)
        self.assertAlmostEqual(kv["temp"], 1.25)
        self.assertEqual(kv["mtp_policy"], "auto")


if __name__ == "__main__":
    unittest.main()
