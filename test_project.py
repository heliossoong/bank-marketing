"""Synthetic boundary tests and aggregate regression checks. No classifier fitting."""

from contextlib import redirect_stdout
from io import StringIO
import json
import unittest

import numpy as np
import pandas as pd

import pipeline as ml
import replay


class ProjectTests(unittest.TestCase):
    def test_history_features(self):
        data = {c: [0, 1] for c in ml.NUMERIC}
        data.update({c: ["unknown", "new"] for c in ml.CATEGORICAL})
        data["pdays"] = [999, 7]
        x = pd.DataFrame(data, columns=ml.FEATURES)
        out = ml.Features(True).fit_transform(x)
        self.assertEqual(out.previously_contacted.tolist(), [0, 1])
        self.assertTrue(np.isnan(out.pdays_effective[0]))
        self.assertEqual(out.pdays_effective[1], 7)
        self.assertEqual(out.previous_log1p[1], np.log(2))
        encoded = ml.NativeCategories().fit(out.iloc[:1]).transform(out)
        self.assertEqual(encoded.job[0], "unknown")
        self.assertTrue(pd.isna(encoded.job[1]))

    def test_nested_membership(self):
        y = np.arange(60) % 2
        seen = []
        for train, holdout, inner in ml.nested_splits(pd.DataFrame({"x": y}), y):
            seen.extend(holdout)
            self.assertFalse(set(train) & set(holdout))
            self.assertCountEqual(train, np.concatenate([v for _, v in inner]))
            for fit, val in inner:
                self.assertFalse(set(fit) & set(val))
                self.assertCountEqual(train, np.r_[fit, val])
        self.assertCountEqual(seen, range(60))

    def test_budget_and_ties(self):
        p = np.full(20, 0.25)
        self.assertEqual(ml.targets(p, {"kind": "positive_margin"}).sum(), 0)
        ids = np.arange(20)[::-1]
        act = ml.targets(p, ml.policy_grid()[-2], ids)
        self.assertEqual(ids[act == 1].tolist(), [2, 1, 0])
        self.assertEqual(ml.profit((ids == 0).astype(int), act), 20)
        with self.assertRaises(ValueError):
            ml.targets([np.nan], ml.policy_grid()[0])

    def test_shared_policy(self):
        y = np.tile([1, 1] + [0] * 18, 3)
        result = ml.best_policy(0.8 * y, y, np.repeat(np.arange(3), 20), np.arange(60))
        self.assertEqual(result["fold_contacts"], [2, 2, 2])
        self.assertEqual(result["total_profit_8000"], 48000)

    def test_policy_replay(self):
        grid = [r for r in replay.read("policies.csv") if r["scope"] == "all"]
        base = next(r for r in replay.read("inner.csv")
                    if r["scope"] == "all" and r["role"] == "cash_base")
        self.assertAlmostEqual(replay.policy_check(grid, base), 317.01, places=2)
        with self.assertRaises(ValueError):
            replay.policy_check(grid[:-1], base)
        grid[0]["calls1"] = "1"
        with self.assertRaises(ValueError):
            replay.policy_check(grid, base)

    def test_selections_and_constructors(self):
        selections = json.loads((replay.DATA / "selected.json").read_text())
        rows = replay.read("inner.csv")
        for i, scope in enumerate(("1", "2", "3", "4", "5", "all")):
            subset = [r for r in rows if r["scope"] == scope]
            rank, nr = replay.select(subset, "auc", 0.0005)
            cash, nc = replay.select(subset, "cash", 240)
            self.assertEqual((nr, nc), ([0, 10, 9, 1, 0, 2][i], 0))
        for task, row in (("ranking", rank), ("targeting", cash)):
            selected = selections[task]
            self.assertEqual(row["id"], selected["id"])
            for part in selected["components"]:
                for seed in part["seeds"]:
                    pipe = ml.make_model(part["spec"], seed, 1)
                    self.assertEqual(pipe.steps[-1][0], "classifier")

    def test_invalid_outer_aggregates(self):
        policies = dict(zip("12345", [1450] * 4 + [1500]))
        for field, value, message in (
            ("v1_pairs2", "5781251", "AUC pair count"),
            ("tp1500", "348", "nested contact cutoffs"),
            ("tp1500", "376", "nested contact cutoffs"),
            ("positives", "348", "class or outcome counts"),
            ("changed_actions", "1", "share these outcome counts"),
        ):
            with self.subTest(field=field, value=value), redirect_stdout(StringIO()):
                rows = replay.read("outer.csv")
                rows[0][field] = value
                with self.assertRaisesRegex(ValueError, message):
                    replay.summarize(rows, policies)

    def test_invalid_inner_aggregates(self):
        with self.assertRaisesRegex(ValueError, "inner auc"):
            replay.values({"auc1": "nan", "auc2": "0.5", "auc3": "0.5"}, "auc")
        grid = [r for r in replay.read("policies.csv") if r["scope"] == "all"]
        base = next(r for r in replay.read("inner.csv")
                    if r["scope"] == "all" and r["role"] == "cash_base")
        grid[0]["n1"] = "0"
        with self.assertRaisesRegex(ValueError, "fold size"):
            replay.policy_check(grid, base)


if __name__ == "__main__":
    unittest.main()
