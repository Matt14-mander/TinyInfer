import csv
import json
import unittest

from miniprefix.benchmarks.dense_serving import ROOT, summarize
from miniprefix.bindings.python.client import NativeEngine


class DenseServingTests(unittest.TestCase):
    def setUp(self):
        self.folder = ROOT/"docs/benchmarks/dense-serving"
        self.runs = json.loads((self.folder/"runs.json").read_text())

    def test_baseline(self):
        with (self.folder/"summary.csv").open() as stream:
            expected = list(csv.DictReader(stream))
        actual = list(summarize(self.runs))
        self.assertEqual(len(expected), len(actual))
        for row, ref in zip(actual, expected):
            for k, v in row.items():
                self.assertAlmostEqual(v, float(ref[k]))

    def test_invalid_evidence(self):
        for obj, key, value in [(self.runs[0], "peak", 0),
                                (self.runs[0]["requests"][0], "admit_step", -1),
                                (self.runs[1]["requests"][0], "tokens", [])]:
            old = obj[key]
            obj[key] = value
            with self.assertRaises(ValueError):
                list(summarize(self.runs))
            obj[key] = old

    def test_invalid_budget(self):
        for backend, budget in [("cpu", 1), ("cpu-w8a8", -1), ("cpu-w8a8", 2**64),
                                ("cpu-w8a8", True)]:
            with self.assertRaises(ValueError):
                NativeEngine("unused", "unused", backend, dense_kv_bytes=budget)
