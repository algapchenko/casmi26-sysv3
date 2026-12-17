"""Generate a self-contained fragment and spectrum explorer for the public example."""

import json
import sys
from pathlib import Path

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdDepictor
from rdkit.Chem.Draw import rdMolDraw2D

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from casmi26.coverage import EXAMPLE, sweep


def generate():
    rec = json.loads(EXAMPLE.read_text(encoding="utf-8"))
    feat, masses, mz, hit = sweep(rec)
    mol = Chem.MolFromSmiles(rec["smiles"])
    Chem.RemoveStereochemistry(mol)
    mol = Chem.MolFromSmiles(Chem.MolToSmiles(mol))
    rdDepictor.Compute2DCoords(mol)
    assert np.array_equal(
        feat["bonds"][:, :2], [[b.GetBeginAtomIdx(), b.GetEndAtomIdx()] for b in mol.GetBonds()]
    )
    draw = rdMolDraw2D.MolDraw2DSVG(600, 520)
    opt = draw.drawOptions()
    opt.useBWAtomPalette()
    opt.clearBackground = False
    opt.padding = 0.055
    opt.bondLineWidth = 2.5
    draw.DrawMolecule(mol)
    coords = [list(draw.GetDrawCoords(i)) for i in range(mol.GetNumAtoms())]
    draw.FinishDrawing()
    content = draw.GetDrawingText().split("<!-- END OF HEADER -->", 1)[1].split("</svg>")[0]
    content = content.replace("#000000", "#152f3e")

    masks = np.unpackbits(feat["m_ret"], axis=1, bitorder="little")[:, : mol.GetNumAtoms()]
    u, v = feat["bonds"][:, :2].T
    assert np.array_equal(
        np.count_nonzero(masks[:, u] != masks[:, v], axis=1), feat["f_meta"][:, 1]
    )

    # In this scan support is monotonic. Verify that every newly reachable
    # position has a compatible channel on the fragment added at that step.
    change = np.diff(hit.astype(int), axis=0, prepend=0)
    assert not (change < 0).any()
    first = np.where(hit.any(0), hit.argmax(0) + 1, 0)
    assert (first > 0).sum() == 39 and np.count_nonzero(first == 245) == 1
    for i, j in zip(*np.where(change == 1), strict=True):
        assert np.nanmin(np.abs(masses[i] - mz[j])) <= 0.005

    data = {
        "points": np.round(coords, 1).tolist(),
        "edges": feat["bonds"][:, :2].tolist(),
        "fragments": [np.flatnonzero(mask).tolist() for mask in masks],
        "mz": np.round(mz, 6).tolist(),
        "height": rec["relative_intensity"],
        "first": first.tolist(),
        "count": hit.sum(axis=1).tolist(),
    }
    template = Path(__file__).with_name("explorer_template.html").read_text(encoding="utf-8")
    page = template.replace("<!-- MOLECULE -->", content).replace(
        "/* DATA */", json.dumps(data, separators=(",", ":"))
    )
    return page


if __name__ == "__main__":
    path = ROOT / "docs" / "fragment-explorer.html"
    path.write_text(generate(), encoding="utf-8", newline="\n")
