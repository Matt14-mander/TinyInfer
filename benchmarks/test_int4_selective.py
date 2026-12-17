"""Offline budget solver and SmolLM2 calibration validation."""
import csv
import itertools
from pathlib import Path
import tempfile
import unittest

from int4_selective import KINDS, LAYERS, knapsack, select


class SelectionTests(unittest.TestCase):
    def test_discrete_budget(self):
        # A density-greedy solver would take a and miss the optimal pair.
        items = [("a", 3, 5), ("b", 2, 3), ("c", 2, 3), ("d", 7, 8)]
        for budget in range(16):
            used, selected = knapsack(items, budget)
            self.assertLessEqual(used, budget)
            self.assertEqual(len(selected), len(set(selected)))
            possible = [(sum(s for _, _, s in subset), -sum(c for _, c, _ in subset))
                        for n in range(len(items)+1) for subset in itertools.combinations(items, n)
                        if sum(c for _, c, _ in subset) <= budget]
            self.assertEqual((sum(s for k, _, s in items if k in selected), -used), max(possible))
        self.assertEqual(knapsack(items, 4), (4, ("b", "c")))

    def test_invalid(self):
        for bad in [(0, 1), (1, -1), (1, float("nan"))]:
            with self.assertRaises(ValueError):
                knapsack([(0, *bad)], 4)
        with self.assertRaises(ValueError):
            knapsack([], -1)

    def test_pinned_and_free(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "tokens.txt").write_text("2 3\n", encoding="ascii")
            path = folder / "probe.csv"
            with path.open("w", newline="", encoding="ascii") as stream:
                writer = csv.writer(stream)
                writer.writerow("group,base_bytes,layer,projection,extra_bytes,sample,kl,rmse".split(","))
                writer.writerow((64, 100, -1, "head", 5, 0, 0.1, 0))
                for layer in range(LAYERS):
                    for kind in KINDS:
                        writer.writerow((64, 100, layer, kind, 1, 0, 1, 1))
                    writer.writerow((64, 100, layer, "layer", 7, 0, 1000, 1))
            with self.assertRaises(ValueError):
                select(folder, 99)
            self.assertEqual(select(folder, 104), {"selected": 104})
            self.assertEqual(select(folder, 105), {"selected": 105, "pinned": 105})
            self.assertEqual((folder / "pinned.plan").read_text().splitlines(), ["64 30 105 1"])
            self.assertEqual(len((folder / "selected.plan").read_text().splitlines()), 6)
            with path.open("a", encoding="ascii") as stream:
                stream.write("64,100,-1,head,5,0,0.1,0\n")
            with self.assertRaises(ValueError):
                select(folder, 105)


if __name__ == "__main__":
    unittest.main()
