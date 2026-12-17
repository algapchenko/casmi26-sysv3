import json
import unittest

import numpy as np

from casmi26.coverage import EXAMPLE, ion_masses
from casmi26.fragments import ADDUCTS, featurize_mol
from casmi26.results import read_csv

try:
    import torch
except ModuleNotFoundError:
    torch = None

if torch is not None:
    from casmi26.models import ForwardModel, collate_from_dicts
    from casmi26.models.objective import training_loss
    from casmi26.models.scoring import score_candidates
    from casmi26.replay import OUTPUTS, replay


@unittest.skipIf(torch is None, "PyTorch is an optional dependency")
class NetworkTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.record = json.loads(EXAMPLE.read_text(encoding="utf-8"))
        cls.ce = np.array([0, 1, 0, 1, 0, 1, 0, 0], dtype=np.float32)
        cls.mz = np.asarray(cls.record["mz"]) + cls.record["mz_adjustment"]
        cls.intensity = np.asarray(cls.record["relative_intensity"], dtype=np.float32)
        cls.pmz = cls.record["precursor_mz"]
        cls.adduct = ADDUCTS.index(cls.record["adduct"])
        cls.features = [
            featurize_mol(s, max_frags=160) for s in (cls.record["smiles"], "CC1CC(O)CCC1")
        ]
        cls.batch = collate_from_dicts(
            cls.features,
            np.repeat(cls.adduct, 2),
            np.stack([cls.ce, cls.ce]),
            np.repeat(cls.pmz, 2),
            "cpu",
        )

    @staticmethod
    def network(curves):
        torch.manual_seed(2026)
        return ForwardModel(
            curves=curves, d=48, df=48, heads=4, g_layers=2, atom_layers=1, f_layers=1, drop=0.0
        )

    def test_support_is_independent_of_network(self):
        for curves in (False, True):
            with torch.no_grad():
                intensity, mz, mask = self.network(curves).eval()(self.batch)
            self.assertEqual(mz.dtype, torch.float64)
            self.assertTrue((intensity[~mask] == 0).all())
            self.assertTrue((intensity[mask] > 0).all())
            for i, features in enumerate(self.features):
                expected = ion_masses(features, self.record["adduct"], self.pmz)
                actual = torch.where(mask[i], mz[i], torch.nan).numpy()
                np.testing.assert_array_equal(expected, actual[: len(expected)])
                self.assertFalse(mask[i, len(expected) :].any())

    def test_initial_curves_have_zero_effect(self):
        base = self.network(False).eval()
        curved = self.network(True).eval()
        with torch.no_grad():
            for left, right in zip(base(self.batch), curved(self.batch), strict=True):
                torch.testing.assert_close(left, right, rtol=0, atol=0)

    def test_loss_gradients_and_scores(self):
        model = self.network(True)
        pred = model(self.batch)
        mz = torch.from_numpy(np.stack([self.mz, self.mz]))
        it = torch.from_numpy(np.stack([self.intensity, self.intensity]))
        loss = training_loss(pred, mz, it, self.batch["pmz"], torch.tensor([[True, True]]))
        self.assertIsNotNone(loss)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        for p in (
            model.head.weight,
            model.atom_kan.w_scalar,
            model.surv_kan.w_surv_unk,
            model.kan_gine.bond_kans[0].num,
        ):
            self.assertTrue(torch.isfinite(p.grad).all())
            self.assertGreater(float(p.grad.abs().sum()), 0.0)
        obs = (self.mz, self.intensity, self.pmz, self.adduct, self.ce)
        raw, adjusted, valid = score_candidates([pred], [obs])
        self.assertTrue(valid.all())
        for s in (raw, adjusted):
            self.assertTrue(np.isfinite(s).all())
            self.assertEqual(s.shape, (2,))

    def test_cached_true_candidate(self):
        pred = np.loadtxt(OUTPUTS, dtype=np.float32, delimiter=",")
        table = {
            x["budget"]: x
            for x in read_csv("case_scores.csv")
            if x["case"] == "CASMI22_125" and x["mode"] == "raw"
        }
        for label, n, score, _ in replay(self.record, pred):
            self.assertAlmostEqual(score, float(table[label]["correct_score"]), delta=1.0e-6)
            self.assertEqual(n, int(table[label]["supported"]))
