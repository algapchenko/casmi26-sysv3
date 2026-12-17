"""Verify the settings and embedded module hashes of a local v13c Kaggle notebook.

The notebook is only parsed as data. No cells are executed.
"""

import argparse
import ast
import base64
import hashlib
import json
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "reference"


def extract(notebook):
    payload = Path(notebook).read_bytes()
    source = "".join(json.loads(payload)["cells"][0]["source"])

    def assignment(name):
        line = next(s for s in source.splitlines() if s.startswith(name + " = "))
        return ast.literal_eval(line.split(" = ", 1)[1])

    modules = {
        name: zlib.decompress(base64.b64decode(item["b64"]))
        for name, item in assignment("EMBED_PAYLOAD").items()
    }
    tree = ast.parse(modules["run_sysv3_v13_sub.py"])
    values = next(
        n.value
        for n in tree.body
        if isinstance(n, ast.Assign)
        and isinstance(n.targets[0], ast.Name)
        and n.targets[0].id == "SYSV3_CFG"
    )
    config = {k.arg: ast.literal_eval(k.value) for k in values.keywords}
    config.update(assignment("CFG_OVERRIDE"))
    hashes = {
        "notebook_sha256": hashlib.sha256(payload).hexdigest(),
        "modules_sha256": {k: hashlib.sha256(v).hexdigest() for k, v in modules.items()},
    }
    return {"v13c_settings.json": config, "source_manifest.json": hashes}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("notebook", type=Path)
    args = parser.parse_args()
    for name, result in extract(args.notebook).items():
        expected = json.loads((REFERENCE / name).read_text(encoding="utf-8"))
        if result != expected:
            raise SystemExit("Mismatch in " + name)
        print(name, "OK")


if __name__ == "__main__":
    main()
