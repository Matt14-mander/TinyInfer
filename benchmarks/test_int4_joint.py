"""Offline regression tests. No model or tokenizer required."""
import unittest
from pathlib import Path
import tempfile
import shutil

import int4_joint as joint
import int4_joint_eval as evaluation
import int4_quality as quality


ROOT = quality.ROOT / "docs/benchmarks/int4-joint"


class JointTests(unittest.TestCase):
    def test_joint_gain_over_static(self):
        # A correlated pair has a smaller additive score but lower measured KL.
        items = {joint.HEAD: (5, 1), 0: (1, 1), 1: (1, 1), 4: (1, .7), 5: (1, .7)}
        def score(p):
            return 0.1 if {4, 5} <= p else 0.5
        head = frozenset([joint.HEAD])
        static, chosen = joint.search(items, joint.BASE+7, head, score)
        self.assertEqual(static, head | {0, 1})
        self.assertEqual(chosen, head | {4, 5})
        self.assertEqual(joint.packed(items, chosen), joint.BASE+7)

    def test_keep_previous_and_reject_invalid_cap(self):
        head = frozenset([joint.HEAD])
        items = {joint.HEAD: (5, 1), 0: (1, 1)}
        for score in (lambda p: 1, lambda p: len(p)):
            _, chosen = joint.search(items, joint.BASE+6, head, score)
            self.assertEqual(chosen, head)
        with self.assertRaises(ValueError):
            joint.search(items, joint.BASE+4, head, len)

    def test_replay_all_budgets(self):
        history = []
        plans = evaluation.check(ROOT, history)
        self.assertTrue(any(row["demoted"] for row in history))
        for row in history:
            self.assertLessEqual(row["after"], row["before"])
        self.assertEqual(len(plans), 6)
        self.assertCountEqual(plans["static_mid"].read_text().splitlines(),
                              (joint.PRIOR / "pinned.plan").read_text().splitlines())
        rows = quality.read(ROOT / "plans.csv")
        for static, selected in zip(rows[::2], rows[1::2]):
            self.assertLessEqual(float(selected["kl"]), float(static["kl"]))
            self.assertEqual(static["packed_bytes"], selected["packed_bytes"])

    def test_corrupted_trace(self):
        trace = quality.read(ROOT / "trace.csv")
        for key, value in (("mask", "0"), ("kl", "nan"), ("packed_bytes", "1")):
            with self.assertRaises(ValueError):
                list(evaluation.replay(joint.prior(), [dict(trace[0], **{key: value}), *trace[1:]]))
        with self.assertRaises(ValueError):
            list(evaluation.replay(joint.prior(), trace[:-1]))

    def test_invalid_plan(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)
            for name in ("plans.csv", "trace.csv", "static_low.plan"):
                shutil.copyfile(ROOT / name, dest / name)
            with (dest / "static_low.plan").open("a") as stream:
                stream.write("0 7\n")
            with self.assertRaises(ValueError):
                evaluation.check(dest)

    def test_frozen_inputs(self):
        texts = quality.frozen_texts(ROOT)
        self.assertEqual(len(texts), 9)
        self.assertEqual({k: texts[k] for k in quality.TEXTS}, quality.TEXTS)
        tokens = (ROOT / "tokens.txt").read_text().splitlines()
        self.assertEqual(len(set(tokens)), 24)
        for line in (ROOT / "samples.txt").read_text().splitlines():
            # A teacher-forced context starts at the document boundary.
            # Shared Python syntax inside two different contexts is allowed.
            ids = line.split(maxsplit=2)[2]
            for prefix in tokens:
                self.assertFalse((ids + " ").startswith(prefix + " "))


if __name__ == "__main__":
    unittest.main()
