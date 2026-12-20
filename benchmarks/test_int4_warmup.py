"""Offline replay and integrity tests for async warmup measurements."""
import csv
from pathlib import Path
import tempfile
import unittest

from int4_deploy import ROOT
from int4_warmup import percentile, summarize, write


class WarmupTests(unittest.TestCase):
    def copy_runs(self, platform):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        folder = Path(tmp.name)
        source = ROOT / "warmup-int4" / platform
        for name in ("startup.csv", "decode.csv", "logits.csv"):
            (folder / name).write_bytes((source / name).read_bytes())
        return folder, source

    def test_percentile(self):
        self.assertEqual(percentile(range(102, 0, -1), .99), 101)
        self.assertEqual(percentile(range(102, 0, -1), .95), 97)

    def test_replay(self):
        for platform in ("linux", "windows"):
            folder, source = self.copy_runs(platform)
            summarize(folder)
            self.assertEqual((folder / "summary.csv").read_text(),
                             (source / "summary.csv").read_text())

    def test_invalid_sample(self):
        folder, source = self.copy_runs("linux")
        for name, index, key, value in (
                ("startup", 0, "resident", "1"), ("startup", 0, "slot", "1"),
                ("startup", 1, "validated", "30"), ("startup", 1, "waits", "32"),
                ("startup", 1, "window", "3"), ("startup", 2, "peak_window", "7"),
                ("decode", 0, "step", "1"), ("decode", 0, "ms", "nan"),
                ("logits", 0, "identical_positions", "64")):
            with self.subTest(field=key):
                path = folder / (name + ".csv")
                with (source / path.name).open() as f:
                    rows = list(csv.DictReader(f))
                rows[index][key] = value
                write(path, rows)
                with self.assertRaises(ValueError):
                    summarize(folder)
                path.write_bytes((source / path.name).read_bytes())
