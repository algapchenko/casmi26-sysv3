"""Compute which measured peaks the forward model can possibly hit, without weights."""

import argparse
import json
from pathlib import Path

import numpy as np

from .fragments import ADDUCTS, CH_ACTIVE, CH_OFFSETS, featurize_mol

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "data" / "casmi22_125.json"


def ion_masses(features, adduct, precursor):
    """Return one row per retained atom set and one column per ion channel.

    The masks below match the forward pass. Even a very confident model cannot
    assign intensity to a masked channel. Mass calculations stay in float64.
    """
    i = ADDUCTS.index(adduct)
    masses = features["f_mass"][:, None] + CH_OFFSETS[i]
    allowed = np.broadcast_to(CH_ACTIVE[i], masses.shape).copy()
    carbon, nitrogen, oxygen = features["f_cno"].T
    # Channel 9 and channels 10-19 can lose small neutral groups. Entries
    # specify only the minimum retained atom counts used by the network.
    for j, (c, n, o) in enumerate(
        [
            (0, 0, 1),
            (0, 0, 1),
            (0, 0, 2),
            (0, 0, 3),
            (1, 0, 1),
            (2, 0, 2),
            (1, 0, 2),
            (0, 1, 0),
            (2, 0, 1),
            (1, 0, 1),
            (1, 0, 2),
        ],
        start=9,
    ):
        allowed[:, j] &= (carbon >= c) & (nitrogen >= n) & (oxygen >= o)
    allowed &= (masses >= 40) & (masses < precursor - 1.5)
    return np.where(allowed, masses, np.nan)


def supported(masses, observed):
    """Replicate the mass-matching step of the spectrum scorer for one candidate.

    Coalesce adjacent predicted masses within 0.005 Da before finding the nearest
    measured peak. An observed peak can receive several predictions but counts once.
    """
    observed = np.asarray(observed, dtype=np.float64)
    if observed.ndim != 1 or not np.isfinite(observed).all() or np.any(np.diff(observed) <= 0):
        raise ValueError("Measured m/z values must be finite and strictly increasing")
    result = np.zeros(len(observed), dtype=bool)
    masses = np.asarray(masses, dtype=np.float64)
    pred = np.sort(masses[np.isfinite(masses)])
    if not len(pred) or not len(observed):
        return result
    starts = np.r_[0, np.flatnonzero(np.diff(pred) > 0.005) + 1]
    centers = np.add.reduceat(pred, starts) / np.diff(np.r_[starts, len(pred)])
    pos = np.searchsorted(observed, centers)
    right = np.minimum(pos, len(observed) - 1)
    left = np.maximum(0, pos - 1)
    idx = np.where(
        np.abs(observed[left] - centers) < np.abs(observed[right] - centers), left, right
    )
    ok = np.abs(observed[idx] - centers) <= np.maximum(0.005, 15e-6 * observed[idx])
    result[idx[ok]] = True
    return result


def sweep(record, limit=320, acyclic=24):
    """Recompute every prefix. New ions may shift an existing mass cluster."""
    f = featurize_mol(record["smiles"], max_frags=limit, max_acyc_pairs=acyclic)
    if f is None or not len(f["f_mass"]):
        raise ValueError("No fragments could be enumerated for this structure")
    masses = ion_masses(f, record["adduct"], record["precursor_mz"])
    observed = np.asarray(record["mz"], dtype=float) + record["mz_adjustment"]
    hits = np.array([supported(masses[:n], observed) for n in range(1, len(masses) + 1)])
    return f, masses, observed, hits


def hindsight_check(masses, observed, hits, limit=160):
    """Retroactively keep the span from the first to last extra match.

    This deliberately uses the measured scan of the true structure. It tests
    whether the fixed budget could hold these positions. It is not a predictor.
    """
    if not 0 < limit < len(hits):
        raise ValueError("The initial limit must lie strictly inside the sweep")
    added = hits[limit:] & ~hits[limit - 1 : -1]
    steps = np.flatnonzero(added.any(axis=1)) + limit
    if not len(steps) or steps[-1] - steps[0] + 1 > limit:
        return None
    start, stop = int(steps[0]), int(steps[-1]) + 1
    keep = np.r_[: limit - (stop - start), start:stop]
    return start, stop, keep, supported(masses[keep], observed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=EXAMPLE)
    args = parser.parse_args()
    record = json.loads(args.input.read_text(encoding="utf-8"))
    features, masses, mz, hits = sweep(record)
    counts = hits.sum(axis=1)
    print(
        f"CASMI 2022 compound {record['casmi_id']}  |  {record['formula']}  |  {record['adduct']}"
    )
    print(f"{len(mz)} retained peaks, {len(masses)} enumerated fragments")
    for n in (160, 244, 245, 273, 320):
        if n <= len(hits):
            print(f"{n:3} fragments: {counts[n - 1]:2}/{len(mz)} peak positions reachable")
    if len(hits) > 160:
        changed = np.flatnonzero(counts[160:] > counts[159])
        if len(changed):
            k = 160 + changed[0]
            print("First increase after 160 at row", k + 1)
            print("New measured m/z:", ", ".join(f"{m:.4f}" for m in mz[hits[k] & ~hits[k - 1]]))
            print("Cut class:", int(features["f_meta"][k, 0]))
        result = hindsight_check(masses, mz, hits)
        if result is not None:
            start, stop, keep, mask = result
            print(
                f"Hindsight check, replacing the last {stop - start} rows with {start + 1} to {stop}"
            )
            print(f"{len(keep)} fragments: {mask.sum()}/{len(mz)} peak positions reachable")
            print("Same peak positions as the widest list:", np.array_equal(mask, hits[-1]))


if __name__ == "__main__":
    main()
