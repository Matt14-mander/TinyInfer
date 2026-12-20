"""Offline validation of cold runs and balanced Decode controls."""
import csv
import itertools
from pathlib import Path
import tempfile
import unittest

from int4_cost import MODES, ORDERS, summarize, write
from int4_deploy import ROOT


class CostTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.source = ROOT / "cost-int4/linux"
        for name in ("startup.csv", "decode.csv", "usage.csv", "logits.csv", "dispatch.csv"):
            (self.folder / name).write_bytes((self.source / name).read_bytes())

    def test_replay(self):
        self.assertCountEqual([pair for row in ORDERS for pair in zip(row, row[1:])],
                              itertools.permutations(MODES, 2))
        summarize(self.folder)
        for name in ("summary.csv", "steady.csv", "blocks.csv"):
            self.assertEqual((self.folder / name).read_text(), (self.source / name).read_text())

    def test_reject_invalid_measurements(self):
        for file, index, field, bad in (
                ("startup", 2, "samples", "29"), ("startup", 2, "check_ns", "0"),
                ("startup", 2, "window_sum", "59"), ("startup", 2, "peak_window", "7"),
                ("startup", 1, "window", "1"), ("startup", 0, "resident", "1"),
                ("usage", 0, "mapping", "1"), ("usage", 0, "cpu_us", "0"),
                ("decode", 0, "affinity", "pin"), ("decode", 0, "ms", "nan"),
                ("dispatch", 2, "submissions", "0"), ("logits", 0, "identical_positions", "64")):
            with self.subTest(field=field):
                path = self.folder / (file + ".csv")
                with path.open() as f:
                    rows = list(csv.DictReader(f))
                rows[index][field] = bad
                write(path, rows)
                with self.assertRaises(ValueError):
                    summarize(self.folder)
                path.write_bytes((self.source / path.name).read_bytes())
