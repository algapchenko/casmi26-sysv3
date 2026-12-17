"""Rebuild the public example from a local copy of the MIST-CF CASMI 2022 archive."""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE_SHA256 = "efcefcb2a3f6125db765db09f22e8daf79f56b7462bb24cab9a1fbc0c5feb806"
SOURCE = "https://doi.org/10.5281/zenodo.8151490"


def extract(archive, number=125):
    raw = Path(archive).read_bytes()
    if hashlib.sha256(raw).hexdigest() != ARCHIVE_SHA256:
        raise ValueError("Expected casmi22.zip from " + SOURCE)
    with ZipFile(io.BytesIO(raw)) as z:
        key = z.read("casmi22/CASMI_2022_key_processed.csv").decode("utf-8-sig")
        mgf = z.read("casmi22/CASMI_processed.mgf").decode("utf-8-sig")
    (record,) = (r for r in csv.DictReader(io.StringIO(key)) if int(r["Compound Number"]) == number)
    (scan,) = (b for b in mgf.split("BEGIN IONS") if f"CASMI_ID={number}" in b.splitlines())
    lines = scan.splitlines()
    precursor = float(next(x.split("=")[1] for x in lines if x.startswith("PEPMASS=")))
    peaks = np.array([ln.split() for ln in lines if ln and ln[0].isdigit()], dtype=float)
    mz, intensity = peaks.T
    valid = (mz >= 40) & (mz < precursor - 1.5) & (intensity >= intensity.max() / 100)
    idx = np.flatnonzero(valid)
    idx = idx[np.argsort(-intensity[idx], kind="stable")[:64]]
    idx = idx[np.argsort(mz[idx])]
    # Keep the original m/z values. The scorer applies its legacy positive-mode
    # adjustment once, so the data file can also be compared with the MGF.
    return {
        "source": SOURCE,
        "file": "casmi22/CASMI_processed.mgf",
        "casmi_id": number,
        "smiles": record["SMILES"],
        "formula": record["Formula"],
        "adduct": record["Adduct"],
        "precursor_mz": precursor,
        "mz_adjustment": -0.00050,
        "mz": mz[idx].tolist(),
        "relative_intensity": np.round(intensity[idx] / intensity.max(), 9).tolist(),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--out", type=Path, default=ROOT / "data" / "casmi22_125.json")
    args = cli.parse_args()
    args.out.write_text(
        json.dumps(extract(args.archive), indent=2) + "\n", encoding="utf-8", newline="\n"
    )
