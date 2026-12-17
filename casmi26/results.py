"""Recalculate the score table from paired ranks. No model files or network required."""

import csv
from collections import Counter
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parents[1] / "data"
PAIRS = ("curves", "standard", "curves_raw", "standard_raw")
STAGES = ("160", "trim", "320")


def read_csv(filename):
    with (DATA / filename).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def rr(ranks):
    """Stored ranks use 0 for no correct candidate among the first 25."""
    a = np.asarray(ranks)
    return np.where((a > 0) & (a <= 25), 1 / np.maximum(1, a), 0.0)


def load_panel(panel):
    rows = [r for r in read_csv("ranks.csv") if r["panel"] == panel]
    if not rows:
        raise ValueError(f"No records for {panel}")
    groups = np.array([int(r["cluster"]) - 1 for r in rows])
    if not np.array_equal(np.unique(groups), np.arange(groups.max() + 1)):
        raise ValueError("Non-contiguous cluster numbers")
    ranks = {arm: np.array([[int(r[f"{arm}_{s}"]) for s in STAGES] for r in rows]) for arm in PAIRS}
    return groups, ranks


def intervals(deltas, groups, repeats=10_000):
    """Paired 95% percentile intervals. Each resample draws whole clusters."""
    size = np.bincount(groups)
    n = len(size)
    totals = np.array([np.bincount(groups, weights=x) for x in deltas]).T
    rng = np.random.default_rng(20261213)
    draws = []
    for i in range(0, repeats, 250):
        sample = rng.integers(n, size=(min(250, repeats - i), n))
        draws.append(totals[sample].sum(axis=1) / size[sample].sum(axis=1)[:, None])
    return np.quantile(np.concatenate(draws), [0.025, 0.975], axis=0).T


def comparisons(panel):
    groups, arms = load_panel(panel)
    rows, deltas = [], []
    for pair, r in arms.items():
        scores = rr(r)
        for before, after in ((0, 2), (0, 1), (1, 2)):
            first = (r[:, after] == 1).astype(int) - (r[:, before] == 1)
            change = scores[:, after] - scores[:, before]
            rows.append(
                dict(
                    panel=panel,
                    n=len(groups),
                    pair=pair,
                    start=STAGES[before],
                    end=STAGES[after],
                    start_mrr=scores[:, before].mean(),
                    end_mrr=scores[:, after].mean(),
                    gain=int((first == 1).sum()),
                    loss=int((first == -1).sum()),
                    delta=change.mean(),
                )
            )
            deltas.append(change)
    for row, (lo, hi) in zip(rows, intervals(deltas, groups), strict=True):
        row.update(lo=lo, hi=hi)
    return rows


def curve_comparison():
    """Compare frozen and learned curves while holding the training stream fixed.

    Both training repeats use the same validation queries. Average the two
    reciprocal rank differences per query before resampling families.
    """
    rows = read_csv("curve_control.csv")
    families = np.array([int(r["cluster"]) - 1 for r in rows])

    def ranks(prefix):
        return np.array([[int(r[f"{prefix}_{i}"]) for r in rows] for i in (1, 2)])

    before, after = ranks("frozen"), ranks("learned")
    flips = (after == 1).astype(int) - (before == 1).astype(int)
    delta = (rr(after) - rr(before)).mean(axis=0)
    lo, hi = intervals([delta], families, repeats=4000)[0]
    return flips, delta.mean(), lo, hi


def main():
    subs = read_csv("submissions.csv")
    print(f"{len(subs)} scored submissions. Selected entries (public -> private)")
    for r in subs:
        if r["selected"] == "1":
            print(f"  {r['label']:17} {r['public']} -> {r['private']}")
    best = max(subs, key=lambda x: float(x["private"]))
    print("Highest private score in history:", best["label"], best["private"])
    flips, delta, lo, hi = curve_comparison()
    print(f"\nLearned curves vs frozen: {delta:+.5f} MRR@25 [{lo:+.5f}, {hi:+.5f}]")
    for run, row in enumerate(flips, start=1):
        print(f"Run {run}: {(row == 1).sum()} first places gained, {(row == -1).sum()} lost")
    print("Gained first place in both runs:", (flips == 1).all(axis=0).sum())
    for panel in ("main", "second"):
        groups, _ = load_panel(panel)
        print(f"\n{panel}: {len(groups)} queries / {len(Counter(groups))} clusters")
        print(
            "Pair          Comparison    Before    After    Delta             95% interval  Top-1 win/loss"
        )
        for r in comparisons(panel):
            print(
                f"{r['pair']:13} {r['start']:>4}->{r['end']:<4}   {r['start_mrr']:.5f}  "
                f"{r['end_mrr']:.5f}  {r['delta']:+.5f}   [{r['lo']:+.5f}, {r['hi']:+.5f}]"
                f"  {r['gain']:3d} / {r['loss']:2d}"
            )


if __name__ == "__main__":
    main()
