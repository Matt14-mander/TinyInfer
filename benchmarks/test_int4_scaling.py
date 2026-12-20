"""Replay real SmolLM2 projection scans without model files."""
import csv
from pathlib import Path
import tempfile
import unittest

from int4_deploy import ROOT, write
from int4_scaling import choose, evaluate, fit


class ScalingTests(unittest.TestCase):
    def copy(self, system):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        source = ROOT / "int4-scaling" / system
        folder = Path(tmp.name)
        for name in ("scan.csv", "decode.csv", "selected.txt"):
            (folder / name).write_bytes((source / name).read_bytes())
        return source, folder

    def test_near_tie(self):
        self.assertEqual(choose({1: 103, 6: 100, 4: 102}), 1)
        self.assertEqual(choose({1: 104, 6: 100, 4: 102}), 4)

    def test_replay(self):
        for system in ("linux", "windows"):
            source, folder = self.copy(system)
            selected = fit(folder)
            evaluate(folder, selected)
            for name in ("projections.csv", "teams.csv", "summary.csv"):
                self.assertEqual((folder / name).read_text(), (source / name).read_text())

    def test_repeat(self):
        source, folder = self.copy("windows")
        (folder / "repeat.csv").write_bytes((source / "repeat.csv").read_bytes())
        evaluate(folder, fit(folder), repeat=True)
        self.assertEqual((folder / "repeat_summary.csv").read_text(),
                         (source / "repeat_summary.csv").read_text())

    def test_reject_corruption(self):
        source, folder = self.copy("linux")
        for name, key, value in (("scan", "round", 1), ("scan", "actual", 16),
                                 ("scan", "calls", 8), ("scan", "dispatch_ns", 1),
                                 ("scan", "bytes", 1), ("decode", "step", 3),
                                 ("decode", "identical_logits", 49151), ("decode", "ns", 0)):
            with self.subTest(key=key):
                path = folder / (name+".csv")
                with path.open() as f:
                    rows = list(csv.DictReader(f))
                rows[0][key] = value
                write(path, rows)
                with self.assertRaises(ValueError):
                    evaluate(folder, fit(folder))
                path.write_bytes((source / path.name).read_bytes())
        (folder / "selected.txt").write_text("1 2 3")
        with self.assertRaises(ValueError):
            evaluate(folder, fit(folder))
