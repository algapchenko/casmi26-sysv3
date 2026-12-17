import unittest

import numpy as np

from casmi26.ranking import (
    base_scores,
    combined_scores,
    deduplicate,
    forward_shortlist,
    settings,
    swap_top_two,
)


def row(n):
    columns = [
        "tier",
        "is_syn",
        "npdb",
        "lotus",
        "pop",
        "ext_v3_cos",
        "ext_v3_nm",
        "lib_cos",
        "dppm",
    ]
    return dict(ik14=list(range(n)), **{name: np.zeros(n) for name in columns})


class RankingTest(unittest.TestCase):
    def test_external_match_suppresses_extra_scores(self):
        x = row(3)
        x["phys2s_rule"] = np.array([0.3, 0.4, 0.5])
        cfg = settings()
        self.assertTrue(np.all(np.diff(combined_scores(x, cfg)) > 0))
        x["ext_v3_cos"][1] = 0.9
        x["ext_v3_nm"][1] = 7
        np.testing.assert_array_equal(combined_scores(x, cfg), base_scores(x, cfg))
        self.assertEqual(combined_scores(x, cfg).argmax(), 1)

    def test_shortlist_union(self):
        x = row(425)
        cfg = settings()
        np.testing.assert_array_equal(forward_shortlist(x, cfg), np.arange(180))
        x["s1_s2b"] = np.arange(425, dtype=float)
        x["ap4_clean"] = np.zeros(425)
        x["ap4_clean"][250] = 1.0
        x["ext_v3_cos"][300] = 0.65
        np.testing.assert_array_equal(forward_shortlist(x, cfg), np.r_[0:180, 250, 300, 375:425])

    def test_veto_and_guards(self):
        x = row(3)
        cfg = settings()
        top = [0, 1, 2]
        vote = np.array([0.2, 0.9, 0.4])
        for name in ["phys2s_rule", "tt6", "ap4_clean", "sfgi_v2_fp8", "lad4_p"]:
            x[name] = vote
        self.assertTrue(swap_top_two(x, top, cfg))
        x["fwdcross_v3"] = -vote
        self.assertFalse(swap_top_two(x, top, cfg))
        x["fwdcross_v3"] = vote
        x["lib_cos"][0] = 0.83
        self.assertFalse(swap_top_two(x, top, cfg))
        x["lib_cos"][0] = 0.0
        x["dppm"][0] = 2.0
        self.assertFalse(swap_top_two(x, top, cfg))

    def test_deduplicate_and_backfill(self):
        items = [("a", (0.9, "C[C@H](F)Cl")), ("b", (0.8, "C[C@@H](F)Cl")), ("c", (0.7, "CCO"))]
        ids, _, _, dropped = deduplicate(items, k_out=2)
        self.assertEqual(ids, ["a", "c"])
        self.assertEqual(dropped, 1)
