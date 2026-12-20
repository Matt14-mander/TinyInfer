"""Replay the MPFQ0004 benchmarks without model files."""
import tempfile
import unittest
from pathlib import Path

from int4_deploy import ROOT
from int4_prefetch import summarize


class PrefetchTests(unittest.TestCase):
    def test_platform_replay(self):
        for platform in ("windows", "linux"):
            source = ROOT / "prefetch-int4" / platform
            with tempfile.TemporaryDirectory() as tmp:
                folder = Path(tmp)
                for filename in ("startup.csv", "logits.csv"):
                    (folder / filename).write_bytes((source / filename).read_bytes())
                summarize(folder)
                self.assertEqual((folder / "summary.csv").read_text(),
                                 (source / "summary.csv").read_text())
                path = folder / "logits.csv"
                path.write_text(path.read_text().replace(",65,", ",64,", 1))
                with self.assertRaises(ValueError):
                    summarize(folder)

    def test_invalid_residency_order_and_token(self):
        source = ROOT / "prefetch-int4/linux"
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "logits.csv").write_bytes((source / "logits.csv").read_bytes())
            raw = (source / "startup.csv").read_text()
            for key, bad in (("resident", "1"), ("slot", "2"), ("token", "0"), ("peak", "1")):
                rows = raw.splitlines()
                fields = rows[1].split(",")
                fields[rows[0].split(",").index(key)] = bad
                rows[1] = ",".join(fields)
                (folder / "startup.csv").write_text("\n".join(rows))
                with self.assertRaises(ValueError):
                    summarize(folder)


if __name__ == "__main__":
    unittest.main()
