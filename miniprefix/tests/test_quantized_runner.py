"""Replay the W8A8 ModelRunner evidence without model files."""
import csv
from pathlib import Path
import unittest


class QuantizedRunnerTests(unittest.TestCase):
    def test_position_coverage(self):
        root = Path(__file__).resolve().parents[2]/"docs/benchmarks/quantized-runner"
        for system in ("windows", "linux"):
            with self.subTest(system=system), (root/f"{system}.csv").open(encoding="ascii") as stream:
                rows = list(csv.DictReader(stream))
                expected = [(text, i) for text in ("english", "chinese", "python")
                            for i in range(1, 97)]
                self.assertEqual([(r["text"], int(r["position"])) for r in rows], expected)
                for r in rows:
                    pos = int(r["position"])
                    self.assertEqual(r["phase"], "prefill" if pos <= 48 else "decode")
                    self.assertEqual((r["vocab"], r["identical"]), ("49152", "1"))
                    self.assertEqual(int(r["chunk_checked"]), int(pos == 14 or pos >= 47))
