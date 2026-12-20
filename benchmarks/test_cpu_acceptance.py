"""Replay the P10.7.4 evidence without downloading a model or tokenizer."""
import json
import shutil
import tempfile
import unittest
from pathlib import Path

import cpu_acceptance as c


class AcceptanceTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.source = c.SOURCE.parent/"cpu-acceptance"
        self.folder = Path(tmp.name)
        shutil.copytree(self.source, self.folder, dirs_exist_ok=True)

    def test_replay(self):
        # Substitute only the recorded text decoding. Validate all numerical
        # metrics, prompt coverage, step ordering and EOS from the raw files.
        answers = json.loads((self.source/"answers.json").read_text(encoding="utf-8"))
        prompts = json.loads((c.SOURCE/"inputs.json").read_text(encoding="utf-8"))["chats"]
        responses = iter(answers[m][k] for m in c.MODES for k in prompts)

        class Recorded:
            def decode(self, ids, skip_special_tokens):
                return next(responses)

        c.summarize(self.folder, Recorded(), 2)
        actual = c.q.read(self.folder/"summary.csv")
        expected = c.q.read(self.source/"summary.csv")
        self.assertEqual([r["mode"] for r in actual], list(c.MODES))
        for row, ref in zip(actual, expected, strict=True):
            self.assertEqual(int(row["targets"]), 1801)
            for key in row.keys()-{"mode"}:
                self.assertAlmostEqual(float(row[key]), float(ref[key]), places=7, msg=key)

    def test_invalid_records(self):
        for filename, key, value in (("time", "slot", "4"), ("time", "ms", "nan"),
                                     ("errors", "vocab", "49151"), ("errors", "step", "1"),
                                     ("errors", "fp_top1", "-1"), ("errors", "mae", "0.5")):
            with self.subTest(key=key):
                path = self.folder/(filename+".csv")
                rows = c.q.read(path)
                rows[0][key] = value
                c.write(path, rows)
                with self.assertRaises(ValueError):
                    c.timings(self.folder, c.q.frozen_texts(c.SOURCE))
                shutil.copyfile(self.source/path.name, path)
