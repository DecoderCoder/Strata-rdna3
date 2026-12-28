#!/usr/bin/env python3
"""CPU unit tests for strict Phase 7/8 benchmark verification."""
import unittest

from bench_phase7 import parse_output
from retrieval_suite import parse_metrics

QUESTION = "What is the storage code of Hamburg? Answer with the number only."
PROMPT = "Read the document.\n\n" + QUESTION
STDERR = "[nc] pp: 24287 tok in 6.000s (4047.83 tok/s) | tg: 64 tok in 0.700s (90.00 tok/s)\n"


class StrictBenchmarkVerification(unittest.TestCase):
    def test_truncated_reasoning_number_is_not_strict(self):
        # Reproduces the Phase 7 gen64 failure mode: the answer occurs in an
        # unclosed reasoning stream when the generation limit is reached.
        out = "[THINK]The code is 34236 and I should answer 34236"
        r = parse_output(out, STDERR, "34236", PROMPT, QUESTION, gen_limit=64, rc=0, timed_out=False)
        self.assertTrue(r["answer_present_anywhere"])
        self.assertTrue(r["answer_present_in_reasoning"])
        self.assertFalse(r["completed_final_answer"])
        self.assertFalse(r["strict_final_exact_match"])
        self.assertFalse(r["reasoning_completed"])
        self.assertTrue(r["output_truncated_by_generation_limit"])
        self.assertTrue(r["hit_generation_limit"])
        self.assertFalse(r["prompt_echo"])
        self.assertFalse(r["invalid_output"])

    def test_completed_final_answer_is_strict(self):
        out = "[THINK]The storage code is 34236.[/THINK]\n34236\n"
        r = parse_output(out, STDERR, "34236", PROMPT, QUESTION, gen_limit=256, rc=0, timed_out=False)
        self.assertTrue(r["answer_present_anywhere"])
        self.assertTrue(r["answer_present_in_reasoning"])
        self.assertTrue(r["completed_final_answer"])
        self.assertTrue(r["strict_final_exact_match"])
        self.assertTrue(r["reasoning_completed"])
        self.assertFalse(r["output_truncated_by_generation_limit"])
        self.assertFalse(r["invalid_output"])

    def test_answer_only_in_reasoning_fails_strict(self):
        out = "[THINK]Maybe 34236.[/THINK]\nunknown"
        r = parse_output(out, STDERR, "34236", PROMPT, QUESTION, gen_limit=80, rc=0, timed_out=False)
        self.assertTrue(r["answer_present_anywhere"])
        self.assertTrue(r["answer_present_in_reasoning"])
        self.assertTrue(r["completed_final_answer"])
        self.assertFalse(r["strict_final_exact_match"])
        self.assertTrue(r["invalid_output"])

    def test_prompt_echo_and_timeout_are_separate(self):
        out = "[THINK]" + QUESTION
        r = parse_output(out, STDERR, "34236", PROMPT, QUESTION, gen_limit=32, rc=124, timed_out=True)
        self.assertTrue(r["prompt_echo"])
        self.assertTrue(r["output_truncated_by_generation_limit"])
        self.assertFalse(r["strict_final_exact_match"])

    def test_retrieval_suite_uses_same_strict_semantics(self):
        out = "[THINK]34236[/THINK]\n34236"
        r = parse_metrics(out, STDERR, "34236", QUESTION, gen_limit=64, rc=0, timed_out=False)
        self.assertTrue(r["strict_final_exact_match"])
        self.assertTrue(r["answer_present_in_reasoning"])
        truncated = parse_metrics("[THINK]34236", STDERR, "34236", QUESTION,
                                  gen_limit=64, rc=0, timed_out=False)
        self.assertFalse(truncated["strict_final_exact_match"])
        self.assertTrue(truncated["answer_present_anywhere"])
        self.assertTrue(truncated["output_truncated_by_generation_limit"])


if __name__ == "__main__":
    unittest.main()
