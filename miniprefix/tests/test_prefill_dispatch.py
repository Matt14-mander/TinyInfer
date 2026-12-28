import csv
from pathlib import Path
import tempfile
import unittest

from miniprefix.benchmarks.prefill_dispatch import SHAPES, STAGES, modes, summarize


class DispatchReportTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "sample.csv"
        self.rows = []
        for b, n in SHAPES:
            for t in (4, 8):
                for m in modes(b*n):
                    jobs = 331 if m in ("separate", "mixed") else 301
                    for i in (-2, -1, 0):
                        row = dict(batch=b, length=n, threads=t, trial=i, mode=m,
                                   submissions=jobs if i < 0 else 0,
                                   last_worker_ns=900000 if i < 0 else 0, identical=1)
                        row.update({s+"_ns": 10000 for s in STAGES})
                        row["prefill_ns"] = 9000000 if i < 0 else (1000000 if jobs == 331 else 800000)
                        self.rows.append(row)

    def report(self, rows):
        with self.path.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=rows[0])
            w.writeheader()
            w.writerows(rows)
        return list(summarize([self.path], 1))

    def test_pairing_and_diagnostic_isolation(self):
        result = self.report(self.rows[::-1])
        self.assertEqual(len(result), 60)
        r = next(r for r in result if r["mode"] == "balanced")
        self.assertEqual((r["control"], r["vs_control_pct"]), ("joint", 0))
        self.assertEqual((r["entry_ms"], r["prefill_ms"], r["paired_reduction_pct"]),
                         (0.9, 0.8, 20))

    def test_incomplete_or_invalid_run(self):
        self.assertRaises(ValueError, self.report, self.rows[:-1])
        self.assertRaises(ValueError, self.report, self.rows + self.rows[:1])
        for i, change in [(0, dict(submissions=300)), (2, dict(identical=0)),
                          (2, dict(submissions=1)), (2, dict(head_ns=0))]:
            rows = self.rows.copy()
            rows[i] = dict(rows[i], **change)
            self.assertRaises(ValueError, self.report, rows)
