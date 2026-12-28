import csv
from pathlib import Path
import tempfile
import unittest

from miniprefix.benchmarks.prefill_acceptance import compare, read_run, shapes


class PrefillAcceptanceTest(unittest.TestCase):
    def setUp(self):
        self.key = (("8", "64", "90", "0", "paged"), 0)
        self.base = dict(hit="57", tokens="56", steps="4", decode_ms="80",
                         prefill_ms="100", serial_ms=125, prefill_cpu_ms="300", peak_bytes="1048576",
                         kv_bytes="128", cow_pages="8")

    def test_pair_metrics(self):
        rows = list(compare([({self.key: self.base},
                              {self.key: dict(self.base, prefill_ms="80", serial_ms=100)})]))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["paired_ttft_reduction_pct"], 20)
        self.assertEqual(rows[0]["serial_normalized_reduction_pct"], 0)
        self.assertEqual(rows[0]["final_tpot_ms"], 20)
        self.assertEqual(rows[0]["final_new_tok_s"], 700)
        self.assertEqual(rows[0]["final_peak_mib"], 1)

    def test_unpaired_or_different_work(self):
        for arm in ({}, {self.key: dict(self.base, tokens="512")},
                    {self.key: dict(self.base, cow_pages="0")}):
            with self.assertRaises(ValueError):
                list(compare([({self.key: self.base}, arm)]))

    def test_coverage_and_logit_guard(self):
        self.assertEqual(len(shapes()), 30)
        self.assertIn(("8", "64", "0", "1", "paged"), shapes())
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "raw.csv"
            row = dict(self.base, batch="8", length="64", pct="90", ragged="0",
                       kv="paged", trial="0", mode="batch", identical="0")
            with path.open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=row)
                writer.writeheader()
                writer.writerow(row)
            with self.assertRaisesRegex(ValueError, "logits"):
                read_run(path, 2)
