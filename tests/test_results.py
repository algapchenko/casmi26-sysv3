import unittest

import numpy as np

from casmi26.results import DATA, comparisons, curve_comparison, load_panel, read_csv, rr


class ResultsTest(unittest.TestCase):
    def test_reciprocal_ranks(self):
        np.testing.assert_array_equal(rr([0, 1, 2, 25, 26]), [0.0, 1.0, 0.5, 0.04, 0.0])

    def test_curve_comparison(self):
        flips, delta, lo, hi = curve_comparison()
        self.assertEqual(flips.shape, (2, 936))
        np.testing.assert_array_equal((flips == 1).sum(1), [10, 13])
        np.testing.assert_array_equal((flips == -1).sum(1), [10, 9])
        self.assertEqual(np.count_nonzero(flips.any(0)), 41)
        self.assertEqual(np.count_nonzero((flips == 1).all(0)), 1)
        np.testing.assert_allclose([delta, lo, hi], [0.00030, -0.00361, 0.00396], atol=5e-6)

    def test_paired_results(self):
        for panel, n, clusters, expected in [
            ("main", 936, 657, [(0.41310, 0.42594, 33, 26), (0.41251, 0.43290, 45, 25)]),
            ("second", 300, 293, [(0.86514, 0.87189, 6, 2), (0.86452, 0.85965, 2, 4)]),
        ]:
            groups, arms = load_panel(panel)
            self.assertEqual(len(groups), n)
            self.assertEqual(len(np.unique(groups)), clusters)
            for ranks in arms.values():
                self.assertEqual(ranks.shape, (n, 3))
                self.assertTrue(((0 <= ranks) & (ranks <= 25)).all())
            rows = comparisons(panel)
            self.assertEqual(len(rows), 12)
            for name, (before, after, gain, loss) in zip(
                ("curves", "standard"), expected, strict=True
            ):
                x, y, z = [r for r in rows if r["pair"] == name]
                self.assertAlmostEqual(x["start_mrr"], before, places=5)
                self.assertAlmostEqual(x["end_mrr"], after, places=5)
                self.assertEqual((x["gain"], x["loss"]), (gain, loss))
                self.assertAlmostEqual(x["delta"], y["delta"] + z["delta"])
                self.assertEqual(x["lo"] > 0, panel == "main")
                self.assertGreater(x["hi"], 0.0)

    def test_example_ranks(self):
        examples = {row["case"]: row for row in read_csv("ranks.csv") if row["case"]}
        self.assertEqual(examples["CASMI22_125"]["n_candidates"], "211")
        for row in read_csv("case_scores.csv"):
            arm = "curves" if row["mode"] == "rule" else "curves_raw"
            self.assertEqual(examples[row["case"]][arm + "_" + row["budget"]], row["rank"])
            self.assertEqual(
                float(row["correct_score"]) > float(row["best_other"]), row["rank"] == "1"
            )

    def test_selections(self):
        rows = read_csv("submissions.csv")
        self.assertEqual(len(rows), 57)
        selected = [(r["public"], r["private"]) for r in rows if r["selected"] == "1"]
        self.assertEqual(selected, [("0.537", "0.384"), ("0.457", "0.437")])
        ordered = sorted(rows, key=lambda r: float(r["private"]), reverse=True)
        self.assertEqual({int(r["attempt"]) for r in ordered[:5]}, set(range(56, 61)))
        self.assertEqual(ordered[3]["selected"], "1")
        best = ordered[0]
        self.assertEqual((best["private"], best["selected"]), ("0.443", "0"))

    def test_submission_groups(self):
        rows = read_csv("submissions.csv")
        public = [r for r in rows if r["series"] == "public_stack"]
        last = [r for r in rows if r["series"] == "last_five"]
        self.assertEqual(len(public), 9)
        self.assertEqual([int(r["attempt"]) for r in last], list(range(56, 61)))
        for group, expected in [(public, (0.374, 0.390)), (last, (0.436, 0.443))]:
            scores = [float(r["private"]) for r in group]
            self.assertEqual((min(scores), max(scores)), expected)
        best = max(r["public"] for r in rows)
        tied = [r for r in rows if r["public"] == best]
        self.assertEqual([r["private"] for r in tied], ["0.381", "0.384"])
        self.assertTrue(all(r in public for r in tied))

    def test_submission_milestones(self):
        rows = {r["attempt"]: r for r in read_csv("submissions.csv")}
        doc = (DATA.parent / "docs" / "method.md").read_text(encoding="utf-8")
        table = doc.split("| Attempt | What changed |", 1)[1].split("\n\n", 1)[0]
        attempts = []
        for line in table.splitlines()[2:]:
            attempt, _, public, private = line.strip("|").split("|")
            attempt = attempt.strip()
            entry = rows[attempt]
            self.assertEqual((public.strip(), private.strip()), (entry["public"], entry["private"]))
            attempts.append(int(attempt))
        self.assertEqual(attempts, [12, 13, 15, 17, 31, 48, 50, 56, 60])

    def test_published_tables(self):
        from scripts.tables import render

        summary, full = render()
        docs = DATA.parent / "docs"
        self.assertIn(summary, (docs / "experiment.md").read_text(encoding="utf-8"))
        self.assertEqual(full, (docs / "comparisons.md").read_text(encoding="utf-8"))
