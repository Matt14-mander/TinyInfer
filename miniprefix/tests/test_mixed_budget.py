import unittest

from miniprefix.benchmarks.mixed_budget import LENGTHS, PREFIX, fairness, prompts, saturation, summarize


class MixedBudgetTests(unittest.TestCase):
    def test_unique_suffixes_and_balanced_lengths(self):
        rows = prompts(48)
        self.assertEqual({len(p) for p in rows}, set(LENGTHS))
        self.assertEqual(len({tuple(p[:PREFIX]) for p in rows}), 1)
        self.assertEqual(len({p[PREFIX] for p in rows}), len(rows))
        for n in LENGTHS:
            self.assertEqual(sum(len(p) == n for p in rows), 16)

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
        self.assertLess(result[0]["jain_requests"], .8)
        self.assertRaises(ValueError, list, summarize(meta, runs[:-1]))
        paired = runs + [dict(run, rate=24) for run in runs]
        self.assertEqual(saturation(paired)["shared"]["final"], 250)
        paired[-1]["metrics"] = dict(metrics, backlogged_fraction=.8)
        self.assertIsNone(saturation(paired)["shared"])
        self.assertIsNone(saturation(runs)["off"])
        self.assertEqual(result[0]["itl_p99_ms"], 100)
        self.assertEqual(result[1]["tpot_ms_p99"], 10)
        self.assertRaises(ValueError, list, summarize(meta, runs + runs[:1]))
        runs[-1]["rows"] = rows[:-1] + [dict(rows[-1], tokens=[1, 3])]
        self.assertRaises(ValueError, list, summarize(meta, runs))
