"""Offline replay for the matched four-way scheduler benchmark."""
from pathlib import Path
import tempfile
import unittest

from int4_deploy import ROOT
from int4_probe_teams import read, summarize, write


class ProbeTests(unittest.TestCase):
    def copy(self, platform):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        folder = Path(tmp.name)
        source = ROOT / "int4-probe-teams" / platform
        for name in ("offline.txt", "calibration.csv", "decode.csv"):
            (folder / name).write_bytes((source / name).read_bytes())
        return folder, source

    def test_replay(self):
        for platform in ("linux", "windows", "windows-repeat"):
            folder, source = self.copy(platform)
            summarize(folder)
            self.assertEqual((folder / "summary.csv").read_text(), (source / "summary.csv").read_text())
            for row in read(folder / "summary.csv"):
                self.assertEqual(int(row["steps"]), 768)
                self.assertLessEqual(float(row["amortized_tok_s"]), float(row["tok_s"]))

    def test_invalid_samples(self):
        folder, source = self.copy("linux")
        for name, index, field, bad in (
                ("calibration", 0, "serial_ns", "1"), ("calibration", 1, "upper2_ns", "0"),
                ("calibration", 1, "median4_ns", "nan"), ("calibration", 1, "upper8_ns", "1"),
                ("calibration", 1, "qkv", "16"), ("calibration", 1, "mode", "gap"),
                ("decode", 0, "step", "2"), ("decode", 0, "identical_logits", "49151"),
                ("decode", 0, "ns", "-1")):
            with self.subTest(field=field):
                path = folder / (name + ".csv")
                rows = read(path)
                rows[index][field] = bad
                write(path, rows)
                with self.assertRaises(ValueError):
                    summarize(folder)
                path.write_bytes((source / path.name).read_bytes())
        (folder / "offline.txt").write_text("linux 1 1 1 1 1")
        with self.assertRaises(ValueError):
            summarize(folder)
