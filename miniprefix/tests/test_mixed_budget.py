import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from miniprefix.benchmarks.mixed_budget import (
    LENGTHS, POLICIES, PREFIX, fairness, policy_order, policy_summary, prompts,
    saturation, saturation_window, summarize, worker,
)


class MixedBudgetTests(unittest.TestCase):
    def test_unique_suffixes_and_balanced_lengths(self):
        rows = prompts(48)
        self.assertEqual({len(p) for p in rows}, set(LENGTHS))
        self.assertEqual(len({tuple(p[:PREFIX]) for p in rows}), 1)
        self.assertEqual(len({p[PREFIX] for p in rows}), len(rows))
        for n in LENGTHS:
            self.assertEqual(sum(len(p) == n for p in rows), 16)

    def test_policy_order(self):
        rounds = [policy_order(POLICIES, rep) for rep in range(4)]
        for column in zip(*rounds):
            self.assertEqual(set(column), set(POLICIES))
        self.assertEqual(len({pair for r in rounds for pair in zip(r, r[1:])}), 12)

    def test_worker_policy_isolation(self):
        TARGET = "MINIPREFIX_DECODE_TARGET_US"
        JOINT = "MINIPREFIX_JOINT_LATENCY"
        AUTO = "MINIPREFIX_AUTO_LATENCY"

        def fail(*args, **kwargs):
            self.assertEqual(kwargs, {"latency_policy": "joint", "decode_target_us": 65000})
            self.assertNotIn(JOINT, os.environ)
            self.assertEqual(os.environ[AUTO], "1")
            self.assertEqual(os.environ[TARGET], "42")
            raise RuntimeError("startup failed")

        with patch.dict(os.environ, {TARGET: "42", AUTO: "1"}):
            os.environ.pop(JOINT, None)
            with patch("miniprefix.benchmarks.mixed_budget.NativeEngine", side_effect=fail):
                with self.assertRaisesRegex(RuntimeError, "startup failed"):
                    with worker("worker", SimpleNamespace(model="model"), 65000, "cpu", joint=True):
                        self.fail("unexpected startup")
            self.assertEqual(os.environ[TARGET], "42")
            self.assertNotIn(JOINT, os.environ)
            self.assertEqual(os.environ[AUTO], "1")

    def test_short_window_excludes_drain(self):
        rows = [dict(arrival_ms=0, token_times_ms=[100*i]) for i in range(1, 31)]
        self.assertEqual(saturation_window(rows, 8), (10, 1))
        for i, q in enumerate(rows):
            q["arrival_ms"] = 100*i
        self.assertEqual(saturation_window(rows, 8), (10, 0))
        self.assertRaises(ValueError, saturation_window, rows[:8], 8)

    def test_fairness_and_tail(self):
        rows = [dict(request_id=str(i), length=n, arrival_ms=i, tokens=[1, 2],
                     ttft_ms=10, tpot_ms=10, latency_ms=20, token_times_ms=[10, 20])
                for i, n in enumerate(LENGTHS)]
        self.assertEqual(fairness(rows), 1)
        rows[-1].update(tpot_ms=100, latency_ms=110, token_times_ms=[10, 110])
        self.assertLess(fairness(rows), .8)
        meta = dict(requests=3, rates=[12], repeats=1)
        metrics = dict(interior_tok_s=250, full_tok_s=200, backlogged_fraction=.94)
        runs = [dict(cache=cache, rate=12, version=v, repeat=0, rows=rows, metrics=metrics)
                for cache in ("off", "shared") for v in ("base", "final")]
        result = list(summarize(meta, runs))
        self.assertEqual(len(result), 16)
        modes = [dict(run, version=v, schedule=dict(fixed=0, joint=0, dynamic=2,
                     used=3, budget=4, plan_ns=2000, prefill_ns=1000000,
                     mixed_ns=2000000, decode_ns=1000000))
                 for run in runs if run["version"] == "base" for v in POLICIES]
        self.assertEqual(len(list(summarize(dict(meta, versions=POLICIES), modes))), 32)
        summary = list(policy_summary(modes))
        self.assertEqual(len(summary), 8)
        self.assertEqual(summary[0]["plan_us_per_step"], 1)
        self.assertEqual(summary[0]["execution_ms_per_step"], 2)
        modes[-1]["rows"] = rows[:-1] + [dict(rows[-1], arrival_ms=77)]
        self.assertRaises(ValueError, list, summarize(dict(meta, versions=POLICIES), modes))
        self.assertLess(result[0]["jain_requests"], .8)
        self.assertRaises(ValueError, list, summarize(meta, runs[:-1]))
        paired = runs + [dict(run, rate=24) for run in runs]
        self.assertEqual(saturation(paired)["shared"]["final"], 250)
        paired[-1]["metrics"] = dict(metrics, backlogged_fraction=.8)
        self.assertIsNone(saturation(paired)["shared"])
        self.assertIsNone(saturation(runs)["off"])
        self.assertEqual(result[0]["itl_p50_ms"], 10)
        self.assertEqual(result[0]["itl_p95_ms"], 100)
        self.assertEqual(result[0]["itl_p99_ms"], 100)
        self.assertEqual(result[1]["tpot_ms_p99"], 10)
        self.assertRaises(ValueError, list, summarize(meta, runs + runs[:1]))
        runs[-1]["rows"] = rows[:-1] + [dict(rows[-1], tokens=[1, 3])]
        self.assertRaises(ValueError, list, summarize(meta, runs))
