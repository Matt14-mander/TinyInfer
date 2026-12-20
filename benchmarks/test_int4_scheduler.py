"""Validate frozen baselines, startup calibration and held-out Decode data."""
import tempfile
import unittest
from pathlib import Path

from int4_scheduler import ROOT, read, summarize, write


class SchedulerTests(unittest.TestCase):
    def copy(self, platform):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        source = ROOT / "int4-scheduler" / platform
        folder = Path(temp.name)
        for name in ("decode.csv", "calibration.csv"):
            (folder / name).write_bytes((source / name).read_bytes())
        return folder, source

    def test_replay(self):
        for platform in ("linux", "windows", "linux/equal-gap", "windows/equal-gap"):
            folder, source = self.copy(platform)
            summarize(folder)
            self.assertEqual((folder / "summary.csv").read_text(), (source / "summary.csv").read_text())
            for row in read(folder / "summary.csv"):
                if row["mode"] == "auto":
                    self.assertGreater(float(row["calibration_ms"]), 0)
                    self.assertLessEqual(float(row["amortized_tok_s"]), float(row["tok_s"]))
                else:
                    self.assertEqual(float(row["calibration_ms"]), 0)
                    self.assertEqual(row["amortized_tok_s"], row["tok_s"])

    def test_reject_bad_records(self):
        folder, source = self.copy("linux")
        for name, field, bad in (
                ("calibration", "run", "1"), ("calibration", "calibration_ns", "nan"),
                ("calibration", "long2_ns", "1"), ("calibration", "ns_per_byte", "0"), ("calibration", "dispatch2_ns", "-1"),
                ("calibration", "offline", "1 1 1 1 1"), ("calibration", "qkv", "16"),
                ("calibration", "head", "3"), ("decode", "identical_logits", "49151"),
                ("decode", "slot", "2"), ("decode", "ns", "0")):
            with self.subTest(field=field):
                path = folder / (name + ".csv")
                rows = read(path)
                rows[0][field] = bad
                write(path, rows)
                with self.assertRaises(ValueError):
                    summarize(folder)
                path.write_bytes((source / path.name).read_bytes())
