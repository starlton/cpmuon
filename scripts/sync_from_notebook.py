"""Refresh legacy/cpmuon_v7/ (the research code the v3–v7 notebooks embed) from the v7 notebook.

The notebook is the source of truth: it writes each module with a `%%writefile cpmuon/<name>.py` cell so it can run
standalone on Kaggle. After editing those cells, run:

    python scripts/sync_from_notebook.py [notebooks/completep_muon_transfer.ipynb]

and commit both the notebook and the regenerated package.
"""
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
nb_path = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "notebooks" / "v7_fineweb_completep_muon.ipynb"
nb = json.loads(nb_path.read_text())
written = []
for cell in nb["cells"]:
    if cell["cell_type"] != "code":
        continue
    src = "".join(cell["source"])
    if src.startswith("%%writefile cpmuon/"):
        first, body = src.split("\n", 1)
        name = first.split("/")[-1].strip()
        (ROOT / "legacy" / "cpmuon_v7" / name).write_text(body)
        written.append(name)
print(f"wrote {len(written)} modules from {nb_path.name}: {', '.join(written)}")
