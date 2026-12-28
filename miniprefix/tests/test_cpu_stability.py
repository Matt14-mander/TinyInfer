import unittest

from miniprefix.benchmarks.cpu_sustained import saturation, verify
from miniprefix.benchmarks.decode_tail import OTHER, PROJECTIONS, paired, point, replay, summarize


class ServingTests(unittest.TestCase):
    def test_accounting(self):
        requests = [dict(prompt_tokens=[1, 2, 3], max_new_tokens=2)] * 2
        for mode, reused in [('off', 0), ('cold', 2), ('hot', 4)]:
            counts = dict(prefix_reused_tokens=reused, forward_tokens=8-reused, decode_fallbacks=0)
            verify(mode, requests, counts)
            for bad in [dict(forward_tokens=0), dict(decode_fallbacks=1)]:
                with self.assertRaises(RuntimeError):
                    verify(mode, requests, {**counts, **bad})
            for wrong in {'off', 'cold', 'hot', 'invalid'} - {mode}:
                with self.assertRaises((ValueError, RuntimeError)):
                    verify(wrong, requests, counts)

    def test_saturation_requires_backlog(self):
        cells = [dict(mode='cold', rate=r, interior_tok_s=v, backlogged_fraction=b)
                 for r,v,b in [(128, 300, 1), (24, 500, .9), (64, 310, .92), (256, 400, .8)]]
        self.assertIsNone(saturation(cells, 'off'))
        self.assertEqual(saturation(cells, 'cold'), dict(rates=[64,128], tok_s=305))


class DecodeTests(unittest.TestCase):
    def setUp(self):
        self.row = dict.fromkeys(OTHER + PROJECTIONS, 1000000)
        self.row.update(elapsed_ns=14000000, attention=2000000, quantize=3000000,
                        wake_sum_ns=8000000, wake_max_ns=2000000, cpu_ms=40, mhz='', valid_cores=0)

    def test_nested_costs_and_missing_frequency(self):
        self.assertEqual(point(self.row)['gap'], 1)
        self.assertIsNone(summarize([self.row])['pearson_elapsed']['mhz'])
        with self.assertRaises(ValueError):
            point(dict(self.row, valid_cores=4))
        with self.assertRaises(ValueError):
            point(dict(self.row, elapsed_ns=100))
        rows = [dict(self.row, elapsed_ns=14000000+i*1000000, mhz=str(4000-i), valid_cores=4)
                for i in range(40)]
        summary = summarize(rows)
        self.assertEqual(summary['tail']['n'], 3)
        self.assertEqual(summary['elapsed_ms']['p99'], 53)
        self.assertAlmostEqual(summary['pearson_elapsed']['mhz'], -1)

    def test_complete_pairs_required(self):
        rows = [dict(self.row, trial=0, spin_us=s, step=i) for s in (0,40) for i in range(40)]
        self.assertIsNone(paired(rows)[0]['within_trial']['mhz'])
        self.assertEqual(paired(rows)[40]['n'], 40)
        for bad in [rows[:-1], rows[:40], rows + rows[:1]]:
            with self.assertRaises(ValueError):
                paired(bad)
        a = dict(batch=8, prompt=256, trial=0, worker='a', step_ns='1000000 '*40)
        b = dict(a, worker='b')
        self.assertEqual(replay([a,b])['a']['pooled']['p99'], 1)
        for bad in [[a], [a,b,a], [a,dict(b,trial=1)], [a,dict(b,step_ns='1')]]:
            with self.assertRaises(ValueError):
                replay(bad)
