"""Build data/fragment_example.json for figure 3 of the write-up.

    python scripts/writeup_fragment_example.py

Uses the fragment code and the public example of this repository (CASMI 2022,
compound 125). It only asks which measured peaks the fragment list can reach by
mass; no network weights are involved.
"""

import json
import sys
from pathlib import Path

import numpy as np
from rdkit import Chem

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from casmi26.coverage import EXAMPLE, sweep


def main():
    record = json.loads(EXAMPLE.read_text(encoding="utf-8"))
    features, masses, mz, hits = sweep(record)          # 320 fragments x 64 peaks
    counts = hits.sum(axis=1)

    # the drawing uses the same atom order as the fragment code
    mol = Chem.MolFromSmiles(record["smiles"])
    Chem.RemoveStereochemistry(mol)
    smiles = Chem.MolToSmiles(mol)
    mol = Chem.MolFromSmiles(smiles)
    bonds = [[b.GetBeginAtomIdx(), b.GetEndAtomIdx()] for b in mol.GetBonds()]
    assert np.array_equal(features["bonds"][:, :2], bonds)

    first = int(np.flatnonzero(counts[160:] > counts[159])[0] + 160)   # 0-based row
    last = int(np.flatnonzero(counts == counts[-1])[0])                 # first row with the final count
    kept = np.flatnonzero(np.unpackbits(features["m_ret"][first], bitorder="little")).tolist()
    kept = [a for a in kept if a < mol.GetNumAtoms()]
    (new_peak,) = np.flatnonzero(hits[first] & ~hits[first - 1])

    group = np.where(hits[159], 0, np.where(hits[-1], 1, 2))            # 0: first 160, 1: only 320, 2: never
    out = {
        "source": "CASMI 2022, compound 125 (doi:10.5281/zenodo.8151490, CC BY 4.0)",
        "formula": record["formula"],
        "adduct": record["adduct"],
        "smiles": smiles,
        "fragment_number": first + 1,
        "last_new_fragment": last + 1,
        "kept_atoms": kept,
        "mz": [round(float(x), 4) for x in mz],
        "intensity": [round(float(x), 5) for x in record["relative_intensity"]],
        "group": [int(g) for g in group],
        "new_peak": int(new_peak),
        "reach": [int(c) for c in counts],
    }
    path = ROOT / "data" / "fragment_example.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"fragment {first + 1}: {len(kept)} atoms kept, new peak m/z {mz[new_peak]:.4f}")
    print(f"reach: {counts[159]} at 160, {counts[first]} at {first + 1}, {counts[last]} at {last + 1}, {counts[-1]} at 320")
    print("groups:", np.bincount(group).tolist(), "->", path)


if __name__ == "__main__":
    main()
