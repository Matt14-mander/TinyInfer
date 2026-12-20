"""Validate the frozen MPFQ0003 startup measurements without a model."""
import shutil
import tempfile
import unittest
from pathlib import Path

from int4_deploy import ROOT
from int4_mmap import summarize


class MappingResults(unittest.TestCase):
    def test_replay(self):
        for system in ("linux", "windows"):
            src = ROOT / "mapped-int4" / system
            with tempfile.TemporaryDirectory() as tmp:
                dest = Path(tmp)
                for filename in ("startup.csv", "sharing.csv", "logits.csv"):
                    shutil.copyfile(src / filename, dest / filename)
                summarize(dest)
                for filename in ("summary.csv", "totals.csv"):
                    self.assertEqual((dest / filename).read_text(), (src / filename).read_text())
                path = dest / "logits.csv"
                path.write_text(path.read_text().replace(",65,", ",64,", 1))
                with self.assertRaises(ValueError):
                    summarize(dest)

    def test_reject_warm_pages_in_cold_trial(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)
            for filename in ("startup.csv", "sharing.csv", "logits.csv"):
                shutil.copyfile(ROOT / "mapped-int4/linux" / filename, dest / filename)
            path = dest / "startup.csv"
            path.write_text(path.read_text().replace("cold,0,copy,0,", "cold,0,copy,1,", 1))
            with self.assertRaises(ValueError):
                summarize(dest)


if __name__ == "__main__":
    unittest.main()
