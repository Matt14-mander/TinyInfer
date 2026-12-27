import csv
import json
import unittest

from unittest.mock import patch

from miniprefix.benchmarks.dense_serving import ROOT, measure, summarize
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

    def test_combined_rotations(self):
        for single, both in zip(summarize(self.runs), summarize(self.runs, self.runs)):
            self.assertEqual(both["requests"], single["requests"] * 2)
            self.assertEqual(both["tok_s"], single["tok_s"])
        with self.assertRaises(ValueError):
            list(summarize(self.runs, self.runs[:-1]))

    def test_invalid_evidence(self):
        for obj, key, value in [(self.runs[0], "peak", 0),
                                (self.runs[0]["requests"][0], "admit_step", -1),
                                (self.runs[1]["requests"][0], "tokens", [])]:
            old = obj[key]
            obj[key] = value
            with self.assertRaises(ValueError):
                list(summarize(self.runs))
            obj[key] = old

    @patch("miniprefix.benchmarks.dense_serving.burst")
    def test_paired(self, burst):
        burst.side_effect = [run for run in self.runs for _ in range(2)]
        pair = measure("new", "model", [], "old")
        self.assertEqual(pair["candidate"], self.runs)
        self.assertEqual(pair["reference"], self.runs)
        self.assertEqual([call.args[0] for call in burst.call_args_list],
                         ["new", "old", "old", "new"] * 4 + ["new", "old"])
        burst.side_effect = [self.runs[0], {"requests": [{"tokens": []}]}]
        with self.assertRaises(ValueError):
            measure("new", "model", [], "old")

    def test_invalid_budget(self):
        for backend, budget in [("cpu", 1), ("cpu-w8a8", -1), ("cpu-w8a8", 2**64),
                                ("cpu-w8a8", True)]:
            with self.assertRaises(ValueError):
                NativeEngine("unused", "unused", backend, dense_kv_bytes=budget)
