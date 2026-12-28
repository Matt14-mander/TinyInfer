import gzip
import json
from pathlib import Path
import tempfile
import unittest

from miniprefix.benchmarks.cpu_sustained import packed_fraction, saturation, validate_cache_pair, validate_pair, verify
from miniprefix.benchmarks.decode_tail import OTHER, PROJECTIONS, paired, point, replay, summarize


class ServingTests(unittest.TestCase):
    def test_packed_fraction(self):
        requests = [dict(prompt_tokens=[1, 2, 3])] * 2
        counts = dict(prefix_reused_tokens=2, packed_prefill_tokens=3)
        self.assertEqual(packed_fraction(requests, counts), .75)
        for packed in (-1, 5):
            with self.assertRaises(ValueError):
                packed_fraction(requests, dict(counts, packed_prefill_tokens=packed))

    def test_accounting(self):
        requests = [dict(prompt_tokens=[1, 2, 3], max_new_tokens=2)] * 2
        for mode, reused in [('off', 0), ('cold', 2), ('hot', 4)]:
            counts = dict(prefix_reused_tokens=reused, forward_tokens=8-reused, decode_fallbacks=0)
            verify(mode, requests, counts)
            for bad in [dict(forward_tokens=0), dict(decode_fallbacks=1), dict(packed_fallbacks=1)]:
                with self.assertRaises(RuntimeError):
                    verify(mode, requests, {**counts, **bad})
            for wrong in {'off', 'cold', 'hot', 'invalid'} - {mode}:
                with self.assertRaises((ValueError, RuntimeError)):
                    verify(wrong, requests, counts)

    def test_identical_serving_inputs(self):
        def write(path, arrival):
            header = dict(worker_sha256=path.name, policy=path.name, rates=[64], repeats=1, requests=1)
            with gzip.open(path, 'wt') as stream:
                print(json.dumps(header), file=stream)
                for mode in ('off', 'cold', 'hot'):
                    print(json.dumps(dict(repeat=0, rate=64, mode=mode, requests=[
                        dict(request_id='r', arrival_ms=arrival, tokens=[42])])), file=stream)
        with tempfile.TemporaryDirectory() as tmp:
            left, right = Path(tmp)/'a.gz', Path(tmp)/'b.gz'
            write(left, 2)
            write(right, 2)
            validate_pair(left, right)
            write(right, 3)
            with self.assertRaises(ValueError):
                validate_pair(left, right)

    def test_cache_behavior_is_paired_even_with_same_tokens(self):
        def write(path, cow):
            counts = dict.fromkeys(("prefix_hits", "prefix_misses", "prefix_reused_tokens",
                                    "prefix_evictions", "kv_cached_blocks", "lookup_calls",
                                    "publish_calls", "forward_tokens", "cow_pages", "cow_bytes",
                                    "packed_fallbacks", "decode_fallbacks"), 0)
            counts["cow_bytes"] = cow
            with gzip.open(path, "wt") as out:
                print(json.dumps(dict(worker_sha256=path.name, policy="blocking", rates=[12],
                                      repeats=1, requests=1)), file=out)
                for mode in ("off", "cold", "hot"):
                    print(json.dumps(dict(rate=12, repeat=0, mode=mode, counters=counts,
                                         requests=[dict(request_id="r", arrival_ms=2, tokens=[1])])), file=out)

        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp)/"a.gz", Path(tmp)/"b.gz"
            write(a, 0)
            write(b, 0)
            validate_cache_pair(a, b)
            write(b, 128)
            with self.assertRaisesRegex(ValueError, "cow_bytes"):
                validate_cache_pair(a, b)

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

    def test_load_aware_counters(self):
        base = dict(self.row, context_switches='100', cpu_samples='10', migrations='1',
                    limit_pct='100', limit_flags='0', worker_tasks='3', attention_team='4')
        rows = [dict(base, trial=0, spin_us=s, budget_us=str(2*s), step=i)
                for s in (0,8) for i in range(40)]
        summary = paired(rows)[8]['counters']
        self.assertEqual(summary['migrations']['mean'], 1)
        self.assertEqual(summary['limit_flags']['n'], 40)
        self.assertIsNone(point(dict(rows[0], context_switches=''))['context_switches'])
        self.assertIsNone(point(dict(rows[0], cpu_samples='0', migrations='0'))['migrations'])
        for bad in [dict(budget_us='25'), dict(migrations='11')]:
            with self.assertRaises(ValueError):
                point({**rows[-1], **bad})

    def test_paired_process_times(self):
        a = dict(batch=8, prompt=256, trial=0, worker='a', step_ns='1000000 '*40, cpu_ms='80')
        b = dict(a, worker='b')
        self.assertEqual(replay([a,b])['b']['median_cpu_ms'], 2)
        del b['cpu_ms']
        with self.assertRaises(ValueError):
            replay([a,b])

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
