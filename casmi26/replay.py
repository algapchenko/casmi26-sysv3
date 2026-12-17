"""Replay the three scores for the true candidate using two saved intensity matrices."""

import argparse
import gzip
import io
import json
from pathlib import Path

import numpy as np
import torch

from .coverage import EXAMPLE, sweep
from .fragments import ADDUCTS, N_ION_CH, featurize_mol
from .models import ForwardModel, collate_from_dicts
from .models.scoring import align_peaks

OUTPUTS = EXAMPLE.with_name("casmi22_125_intensity.csv.gz")


@torch.inference_mode()
def predict(record, paths):
    """Regenerate the two matrices with the original pair of PhysKAN v3 checkpoints."""
    models = [ForwardModel.from_checkpoint(p) for p in paths]
    if not all(m.curves for m in models):
        raise ValueError("This example uses the two PhysKAN v3 models")
    torch.set_num_threads(1)
    # Stepped collision energy is stored as 20, 40 and 60 together.
    ce = np.array([[0, 1, 0, 1, 0, 1, 0, 0]], dtype=np.float32)
    result = []
    for limit in [160, 320]:
        features = featurize_mol(record["smiles"], max_frags=limit, max_acyc_pairs=24)
        batch = collate_from_dicts(
            [features],
            np.array([ADDUCTS.index(record["adduct"])]),
            ce,
            np.array([record["precursor_mz"]]),
            "cpu",
        )
        pred = [model(batch)[0][0] for model in models]
        result.append(torch.stack(pred).mean(0).numpy())
    return np.concatenate(result)


def save_outputs(path, outputs):
    # Nine significant figures preserve float32 values on a text round trip.
    buf = io.StringIO()
    np.savetxt(buf, outputs, fmt="%.9g", delimiter=",")
    Path(path).write_bytes(gzip.compress(buf.getvalue().encode("ascii"), mtime=0))


def replay(record, outputs):
    if outputs.shape != (480, N_ION_CH) or not np.isfinite(outputs).all() or (outputs < 0).any():
        raise ValueError("Expected 160 + 320 rows of nonnegative channel intensities")
    _, masses, mz, hits = sweep(record)
    valid = np.isfinite(masses)
    mz_calc = np.nan_to_num(masses)
    obs = np.array(record["relative_intensity"], dtype=np.float32)
    # Change the admissible outputs without recalculating the wide predictions.
    for stage, intensity in (
        ("160", outputs[:160]),
        ("trim", outputs[160:320]),
        ("320", outputs[160:]),
    ):
        k = len(intensity)
        if np.any(intensity[~valid[:k]]):
            raise ValueError("Nonzero intensity on a forbidden channel")
        tensors = [torch.from_numpy(a[None]) for a in (intensity, mz_calc[:k], valid[:k])]
        pp, js, cosine, support, ok, _ = align_peaks(*tensors, mz, obs)
        if not ok[0] or not np.array_equal(support[0], hits[k - 1]):
            raise ValueError("Model and geometry disagree on the supported m/z positions")
        terms = 0.75 * js[0].astype(float) + 0.25 * cosine[0].astype(float)
        yield stage, int(support[0].sum()), float(terms.sum()), pp[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoints",
        type=Path,
        nargs=2,
        metavar=("S1", "S2"),
        help="Optional original PhysKAN v3 checkpoints to verify the cached predictions",
    )
    args = parser.parse_args()
    record = json.loads(EXAMPLE.read_text(encoding="utf-8"))
    outputs = np.loadtxt(OUTPUTS, dtype=np.float32, delimiter=",")
    if args.checkpoints:
        fresh = predict(record, args.checkpoints)
        np.testing.assert_allclose(fresh, outputs, rtol=2e-4, atol=1e-6)
        outputs = fresh
    print("CASMI 2022 compound 125, true candidate, unadjusted spectral similarity")
    for stage, count, score, _ in replay(record, outputs):
        print(f"{stage:>4}   {count:2d}/64 possible peak matches   score {score:.6f}")


if __name__ == "__main__":
    main()
