"""Replay archived worker measurements after restoring benchmarks-archive-v1."""
import csv
import json
from pathlib import Path
import unittest

from miniprefix.benchmarks.dense_serving import summarize

REPORTS = Path(__file__).resolve().parents[1] / "docs" / "benchmarks"


class DenseServingEvidenceTests(unittest.TestCase):
    def test_baseline(self):
        folder = REPORTS / "dense-serving"
        runs = json.loads((folder / "runs.json").read_text(encoding="utf-8"))
        with (folder / "summary.csv").open(encoding="ascii") as stream:
            expected = list(csv.DictReader(stream))
        actual = list(summarize(runs))
        self.assertEqual(len(expected), len(actual))
        for row, ref in zip(actual, expected):
            for key, value in row.items():
                self.assertAlmostEqual(value, float(ref[key]))


class QuantizedRunnerTests(unittest.TestCase):
    def test_position_coverage(self):
        root = REPORTS / "quantized-runner"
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
