import unittest

from unittest.mock import patch

from miniprefix.benchmarks.dense_serving import KV, N, OUTPUT, SLOTS, measure, summarize
from miniprefix.bindings.python.client import NativeEngine


class DenseServingTests(unittest.TestCase):
    def setUp(self):
        # Each wave of requests emits one token per millisecond per slot.
        self.runs = []
        for trial in range(len(SLOTS)):
            for slots in SLOTS[trial:] + SLOTS[:trial]:
                requests = []
                for i in range(N):
                    start = (i // slots) * OUTPUT * 1_000_000
                    requests.append(dict(
                        submit=0, admit_step=start, tokens=[i] * OUTPUT,
                        events=[start + (j + 1) * 1_000_000 for j in range(OUTPUT)],
                    ))
                self.runs.append(dict(trial=trial, slots=slots, peak=slots * KV, requests=requests))

    def test_latency_and_throughput(self):
        rows = list(summarize(self.runs))
        self.assertEqual([row["slots"] for row in rows], list(SLOTS))
        for row in rows:
            waves = N // row["slots"]
            self.assertEqual(row["requests"], len(SLOTS) * N)
            self.assertEqual(row["queue_mean_ms"], (waves - 1) * OUTPUT / 2)
            self.assertEqual(row["ttft_p95_ms"], (waves - 1) * OUTPUT + 1)
            self.assertEqual(row["tpot_ms"], 1)
            self.assertEqual(row["itl_p99_ms"], 1)
            self.assertAlmostEqual(row["tok_s"], 1000 * row["slots"])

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
