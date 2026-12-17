import json
import unittest

import numpy as np

from casmi26.coverage import EXAMPLE, hindsight_check, supported, sweep
from casmi26.fragments import featurize_mol
from casmi26.results import read_csv


class ExampleTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.record = json.loads(EXAMPLE.read_text(encoding="utf-8"))
        cls.features, cls.masses, cls.measured, cls.hits = sweep(cls.record)

    def test_row_245(self):
        counts = self.hits.sum(1)
        self.assertEqual(len(self.measured), 64)
        self.assertTrue((counts[4:244] == 1).all())
        self.assertEqual(counts[244], 2)
        self.assertEqual(counts[-1], 39)
        np.testing.assert_array_equal(self.features["f_meta"][244, :3], [3, 2, 23])
        self.assertAlmostEqual(self.masses[244, 14], 257.18999185, places=7)
        np.testing.assert_allclose(
            self.measured[self.hits[244] & ~self.hits[243]], [257.1893], atol=1.0e-8
        )

    def test_hindsight_check(self):
        start, stop, keep, mask = hindsight_check(self.masses, self.measured, self.hits)
        self.assertEqual((start + 1, stop), (245, 273))
        np.testing.assert_array_equal(keep, np.r_[0:131, 244:273])
        np.testing.assert_array_equal(mask, self.hits[-1])
        self.assertEqual(mask.sum(), 39)
        self.assertTrue(np.all(self.features["f_meta"][start:stop, 0] == 3))
        without = np.delete(self.masses, np.arange(start, stop), axis=0)
        self.assertEqual(supported(without, self.measured).sum(), 5)

    def test_support_matches_archive(self):
        data = read_csv("casmi22_125_support.csv")
        for stage, k in [("160", 160), ("trim", 160), ("320", 320)]:
            rows = [r for r in data if r["budget"] == stage]
            np.testing.assert_allclose(
                [float(r["adjusted_mz"]) for r in rows], self.measured, atol=1.0e-7
            )
            np.testing.assert_array_equal(
                [r["correct_candidate_matches"] == "True" for r in rows], self.hits[k - 1]
            )
        peak = np.argmax(self.record["relative_intensity"])
        self.assertAlmostEqual(self.measured[peak], 105.033, places=6)
        self.assertEqual(int(data[peak]["other_candidates_matching"]), 86)
        self.assertTrue(self.hits[159, peak])

    def test_prefix_order(self):
        short = featurize_mol(self.record["smiles"], max_frags=160, max_acyc_pairs=24)
        for k in ["m_ret", "m_cut", "f_mass", "f_meta", "f_cno"]:
            np.testing.assert_array_equal(short[k], self.features[k][:160])

    def test_merge_and_tolerance(self):
        # Without coalescence both 100.000 and 100.004 would count separately.
        np.testing.assert_array_equal(supported([100.0, 100.004], [100.0, 100.005]), [True, False])
        np.testing.assert_array_equal(supported([100.006, 800.010], [100.0, 800.0]), [False, True])
        self.assertFalse(supported([np.nan], [100.0]).any())
        with self.assertRaises(ValueError):
            supported([100.0], [104.0, 100.0])

    def test_invalid_inputs(self):
        self.assertIsNone(featurize_mol("O"))
        with self.assertRaises(ValueError):
            featurize_mol("CCC", max_frags=0)
