"""CPU regression tests for the TP2 phase benchmark data checks."""

from pathlib import Path
import struct
import tempfile
import unittest

from bench_phase import logit_digest, parse_log


class PhaseChecks(unittest.TestCase):
    def test_require_complete_ordered_shards(self):
        def shard(step, rank, pos, chunk):
            return struct.pack("<5I", step, rank, 131072, pos, chunk) + bytes(4 * 131072)

        prefix = b"NCLOGIT1" + shard(0, 0, 61, 62) + shard(0, 1, 61, 62) + shard(1, 0, 62, 1)
        last = shard(1, 1, 62, 1)
        with tempfile.TemporaryDirectory() as tmp:
            capture = Path(tmp) / "capture"
            capture.write_bytes(prefix + last)
            self.assertEqual(len(logit_digest(capture, 2)), 64)
            for bad in (b"", last[:-4], last + b"\0", shard(1, 0, 62, 1),
                        shard(1, 1, 63, 1), shard(1, 1, 62, 2)):
                capture.write_bytes(prefix + bad)
                with self.assertRaises(ValueError):
                    logit_digest(capture, 2)

    def test_reverse_transitions(self):
        header = "spill tier: profile=mixed (loaded)\npolicy decayed-LFU\n"
        reload = ("fast_reload=1 copies=134\n"
                  "prefill->decode resident: total_ms=350.0 extend_bytes=90 reload_bytes=120\n")
        log = header + reload * 3 + "tg: 12 tok in 2.0s (5.5 tok/s)"
        self.assertEqual(parse_log(log, 1, 12, 4), ((90, 120), [350.0] * 3, 5.5))
        for bad in (log.replace(reload, "", 1), log.replace("=120", "=10", 1),
                    log.replace("copies=134", "copies=0"), log.replace("loaded", "missing"),
                    log.replace("fast_reload=1", "fast_reload=0"), log.replace("12 tok", "11 tok")):
            with self.assertRaises(ValueError):
                parse_log(bad, 1, 12, 4)


if __name__ == "__main__":
    unittest.main()
