"""Offline tests for target alignment, objective scoring and budget controls."""
import json
import shutil
import tempfile
import unittest
from pathlib import Path

import int4_quality as quality
from int4_objective import FROZEN, examples, objective, select
from int4_objective_eval import generation, paired_losses, rotation, unique

ROOT = quality.ROOT / "docs/benchmarks/int4-objective"


class ObjectiveTests(unittest.TestCase):
    def test_teacher_forcing(self):
        self.assertEqual(list(examples(list(range(6)))), [[0, 1, 2], [0, 1, 2, 3, 4], list(range(6))])
        for length in (0, 5, 66):
            with self.assertRaises(ValueError):
                list(examples(list(range(length))))

    def test_scoring(self):
        a, b = dict(kl=.1, nll=2.), dict(kl=.2, nll=1.)
        self.assertLess(objective(a, 0), objective(b, 0))
        self.assertGreater(objective(a, .5), objective(b, .5))
        self.assertEqual(objective(a, 1), 2.)
        for weight in (-1, 2, float("nan")):
            with self.assertRaises(ValueError):
                objective(a, weight)
        for field in a:
            for value in (float("nan"), float("inf"), -1):
                with self.assertRaises(ValueError):
                    objective({**a, field: value}, .5)

    def test_calibration_is_separate(self):
        lines = (ROOT / "targets.txt").read_text().splitlines()
        self.assertEqual(len(lines), 96)
        prefixes = set()
        for offset in range(0, len(lines), 3):
            group = [list(map(int, row.split())) for row in lines[offset:offset+3]]
            self.assertEqual(group, list(examples(group[-1])))
            for row in group:
                self.assertTrue(all(0 <= i < 49152 for i in row))
                prefixes.add(tuple(row[:-1]))
        self.assertEqual(len(prefixes), len(lines))
        samples = (ROOT / "samples.txt").read_text().splitlines()
        self.assertEqual(len(samples), 42)
        for sample in samples:
            ids = tuple(map(int, sample.split()[2:]))
            for prefix in prefixes:
                self.assertFalse(any(ids[i:i+len(prefix)] == prefix for i in range(len(ids))))
        self.assertEqual(samples[:24], (FROZEN / "samples.txt").read_text().splitlines())
        inputs = json.loads((ROOT / "inputs.json").read_text(encoding="utf-8"))
        self.assertEqual(len(inputs["texts"]), 15)
        self.assertEqual(len(inputs["chats"]), 27)

    def test_document_influence(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "samples.txt").write_text("text a 1 2 3\ntext b 1 2\n")
            (folder / "loss.csv").write_text(
                "variant,text,position,nll\nk,a,1,2\nk,a,2,2\nk,b,1,1\n"
                "m,a,1,1\nm,a,2,1\nm,b,1,2\n")
            aliases = [dict(mode=key + "_" + label, measured=key[0] if label != "high" else "k")
                       for label in ("low", "mid", "high") for key in ("kl", "mix")]
            paired_losses(folder, aliases)
            rows = quality.read(folder / "paired_losses.csv")
            self.assertGreater(float(rows[0]["leave_out_ppl_ratio"]), 1)
            self.assertLess(float(rows[1]["leave_out_ppl_ratio"]), 1)
            self.assertEqual(float(rows[-1]["leave_out_ppl_ratio"]), 1)

    def test_rotating_slots(self):
        order = (quality.BASE, "other")
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            path = folder / "rotate.csv"
            rows = ["text,trial,slot,mode,decode_ms"]
            for key in quality.TEXTS:
                for trial in range(2):
                    rows.extend([f"{key},{trial},{trial},w8a8,10",
                                 f"{key},{trial},{1-trial},other,8"])
            path.write_text("\n".join(rows))
            rotation(folder, order)
            _, result = quality.read(folder / "timing.csv")
            self.assertEqual(float(result["speedup"]), 1.25)
            rows[-1] = rows[-1].replace(",0,other", ",1,other")
            path.write_text("\n".join(rows))
            with self.assertRaises(ValueError):
                rotation(folder, order)

    def test_generation_accounting(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "inputs.json").write_text(json.dumps({"chats": {"a": [], "b": []}}))
            records = ["variant,prompt,step,token"]
            for key, ids in (("a", [1, 1, 1, 1, 1, 2]), ("b", [1, 1, 1, 1])):
                records.extend(f"m,{key},{i},{token}" for i, token in enumerate(ids))
            (folder / "chat.csv").write_text("\n".join(records))
            generation(folder, ("m",), 2)
            row, = quality.read(folder / "generation.csv")
            self.assertEqual(int(row["ended"]), 1)
            self.assertEqual(float(row["mean_tokens"]), 4.5)
            self.assertEqual(int(row["total_4grams"]), 3)
            self.assertAlmostEqual(float(row["repetition"]), 1/3)

    def test_replay_and_deduplication(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            shutil.copy(ROOT / "scores.csv", folder)
            plans = select(folder, create=True)
            for name, path in plans.items():
                self.assertEqual(path.read_text(), (ROOT / path.name).read_text())
            modes, aliases = unique(plans)
            self.assertEqual(len(modes), 5)
            self.assertEqual(aliases[-1], {"mode": "mix_high", "measured": "kl_high"})
            rows = quality.read(folder / "plans.csv")
            for kl, mix in zip(rows[::2], rows[1::2]):
                self.assertEqual(kl["packed_bytes"], mix["packed_bytes"])
                self.assertLessEqual(float(kl["kl"]), float(mix["kl"]))
                self.assertLessEqual(float(mix["mix"]), float(kl["mix"]))
            plans["mix_low"].write_text("64 30 1 1\n")
            with self.assertRaises(ValueError):
                select(folder)

    def test_missing_and_mispriced_candidate(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "scores.csv"
            data = (ROOT / path.name).read_text().splitlines()
            for lines in (data[:-1], data + data[1:2], [*data[:-1], data[-1].replace("106610688", "1")]):
                path.write_text("\n".join(lines))
                with self.assertRaises(ValueError):
                    select(path.parent, create=True)


if __name__ == "__main__":
    unittest.main()
