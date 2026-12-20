"""Assemble notebooks/v8_tabformer_law_test.ipynb: header + the cpmuon library and research/tfm code embedded with
%%writefile (so the notebook runs standalone on Kaggle) + notebooks/src/v8_tabformer_body.py.

    python scripts/build_v8_notebook.py [--profile smoke] [--out path.ipynb]
"""
import argparse
import pathlib
import re

import nbformat

ROOT = pathlib.Path(__file__).resolve().parents[1]

HEADER_MD = """# Does the transfer law hold on transactions? CompleteP × Muon on IBM TabFormer (v8)

**What this tests.** The FineWeb-edu study (v3-v7, 1,242 runs) produced a candidate law for how the optimal learning
rate of a CompleteP + Muon/AdamW model moves with width and training length (`docs/the_law.md`). Before running
anything on transactions, eight predictions were registered in `paper/predictions_tabformer.json`. This notebook
trains the same model family on **IBM's TabFormer credit-card transactions** (24.4M transactions, 2,000 users) and
scores each prediction as **confirmed** or **refuted**.

| § | what | predictions |
|---|---|---|
| 4 | calibration sweep at the proxy; anchors the law's level on this data | |
| 5 | coordinate check, width and depth | |
| 6 | width 128-512 at 1k steps, both Muon width rules | P1, P3 |
| 7 | depth 4-16, alpha = 1 | P7 |
| 8 | training length 4k, 8k, 16k steps (grids centred on the law's predictions) | P1-P6, P8 |
| 9 | width 1024 at 1k steps | P1 |
| 10 | fraud probe: do better-pretrained models give better fraud features? | |
| 11-12 | fit the law on TabFormer, score the predictions, compare both domains | all |

### Running on Kaggle
1. *Add Input* → search **credit card transactions** → add the dataset by **ealtman2019** (IBM TabFormer). Or turn
   *Internet* on and the notebook downloads it from IBM's GitHub.
2. *Settings → Accelerator → GPU T4 ×2*.
3. *Save Version → Save & Run All (Commit)*. Estimated **~27 GPU-hours ≈ 14 hours on 2× T4**, so it needs **two
   sessions** (Kaggle stops a session at 12 hours). Blocks run in priority order and every finished run is cached;
   measured estimates are printed before each block. Check your weekly GPU quota first.
4. To resume: *Add Input → Notebook Output Files* → this notebook's previous version, then *Save & Run All* again.
   Finished runs and the prepared data are reused.
5. Download `results_kaggle.zip` from the Output tab (`report.html`, `SUMMARY.md`, `predictions_scored.json`, CSVs,
   figures, the raw cache and the code).

Every learning-rate grid after §4 is centred on the law's prediction and extends itself if the optimum lands on an
edge, so a wrong law costs extra runs but never a wrong answer.
"""

SETUP = r'''import os, sys, math, time, json, glob, shutil, base64, dataclasses
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from IPython.display import display, Markdown

N_GPU = torch.cuda.device_count()
names = [torch.cuda.get_device_name(i) for i in range(N_GPU)]
PROFILE = os.environ.get("CPM_PROFILE", "kaggle" if N_GPU else "smoke")
ON_KAGGLE = os.path.exists("/kaggle/working")
ROOT = "/kaggle/working" if ON_KAGGLE else "."
OUT = os.path.join(ROOT, f"results_{PROFILE}")
os.makedirs(f"{OUT}/figures", exist_ok=True)
for d in ("cpmuon/models", "tfm"):
    os.makedirs(d, exist_ok=True)
if os.path.abspath(".") not in sys.path:
    sys.path.insert(0, os.path.abspath("."))
print(f"profile={PROFILE}  GPUs={N_GPU} {names}  kaggle={ON_KAGGLE}")'''

IMPORTS = r'''import importlib
import cpmuon, tfm
from tfm import common, jobs
from tfm import data as tfm_data
from tfm import train as tfm_train
for m in (cpmuon, tfm_data, tfm_train, jobs):
    importlib.reload(m)
print("cpmuon", cpmuon.__version__)

PROFILES = {
    "kaggle": dict(
        max_users=None, block_size=128, batch_size=32, head_dim=64, eval_iters=20, base_width=128, base_depth=2,
        depth=4, step_unit=1, seeds=[0, 1], calib_grid=[float(x) for x in range(-10, -1)],
        widths=[128, 256, 512], wide=1024, half_1k=1.5, half_long=1.0, half_wide=1.0, depths=[4, 8, 16],
        coord_widths=[128, 256, 512, 1024, 2048], coord_depths=[2, 4, 8, 16, 32],
        # (steps, {width: seeds}, rules), in priority order
        horizon_blocks=[(4000, {128: [0, 1], 256: [0, 1], 512: [0, 1]}, ("mup", "spectral")),
                        (8000, {128: [0, 1], 256: [0, 1]}, ("mup", "spectral")),
                        (8000, {512: [0]}, ("mup", "spectral")),
                        (16000, {128: [0, 1], 256: [0]}, ("mup", "spectral"))],
        target=(512, 8), probe_steps=[2000, 8000]),
    "smoke": dict(
        max_users=60, block_size=128, batch_size=8, head_dim=16, eval_iters=2, base_width=32, base_depth=2,
        depth=2, step_unit=0.04, seeds=[0], calib_grid=[float(x) for x in range(-8, -2)],
        widths=[32, 64], wide=128, half_1k=1.0, half_long=0.5, half_wide=0.5, depths=[2, 4],
        coord_widths=[32, 64, 128], coord_depths=[2, 4, 8],
        horizon_blocks=[(4000, {32: [0], 64: [0]}, ("mup", "spectral")), (8000, {32: [0], 64: [0]}, ("mup", "spectral"))],
        target=(64, 2), probe_steps=[2000]),
}
P = PROFILES[PROFILE]

CAT = ["#257de0", "#f47230", "#00a383", "#6a4ce2", "#f2a600"]
_R = ["#a9cdf6", "#84b9f3", "#6aabf1", "#338ced", "#1b64be", "#0e3d7e"]
def RAMP(n):
    return [_R[round(i * (len(_R) - 1) / max(1, n - 1))] for i in range(n)] if n > 1 else [_R[4]]
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 150, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "legend.frameon": False, "font.size": 10})'''


def cells_from_src(src):
    out = []
    for c in re.split(r"^# %%", src, flags=re.M)[1:]:
        header, _, body = c.partition("\n")
        body = body.strip("\n")
        if header.strip().startswith("[markdown]"):
            out.append(nbformat.v4.new_markdown_cell(
                "\n".join(l[2:] if l.startswith("# ") else l.lstrip("#") for l in body.splitlines())))
        else:
            out.append(nbformat.v4.new_code_cell(body))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default=None)
    ap.add_argument("--out", default=str(ROOT / "notebooks" / "v8_tabformer_law_test.ipynb"))
    a = ap.parse_args()
    nb = nbformat.v4.new_notebook()
    nb.cells.append(nbformat.v4.new_markdown_cell(HEADER_MD))
    nb.cells.append(nbformat.v4.new_markdown_cell("## 0. Setup"))
    setup = SETUP if not a.profile else SETUP.replace('os.environ.get("CPM_PROFILE", "kaggle" if N_GPU else "smoke")',
                                                     f'os.environ.get("CPM_PROFILE", "{a.profile}")')
    nb.cells.append(nbformat.v4.new_code_cell(setup))
    nb.cells.append(nbformat.v4.new_markdown_cell(
        "## 1. Code: the `cpmuon` library (also on PyPI-ready form in the repo) and the TabFormer research code\n"
        "Written to disk so the notebook runs standalone. The library is tested in the repo (`pytest`), including exact "
        "parity with the code behind the FineWeb study."))
    files = sorted((ROOT / "cpmuon").rglob("*.py")) + sorted((ROOT / "research" / "tfm").glob("*.py"))
    for f in files:
        rel = f.relative_to(ROOT / "research") if "research" in f.parts else f.relative_to(ROOT)
        nb.cells.append(nbformat.v4.new_code_cell(f"%%writefile {rel.as_posix()}\n" + f.read_text().rstrip("\n")))
    nb.cells.append(nbformat.v4.new_code_cell("%%writefile law_fineweb.json\n" + (ROOT / "paper" / "law.json").read_text().strip()))
    nb.cells.append(nbformat.v4.new_code_cell("%%writefile predictions_tabformer.json\n" +
                                              (ROOT / "paper" / "predictions_tabformer.json").read_text().strip()))
    nb.cells.append(nbformat.v4.new_code_cell(IMPORTS))
    nb.cells += cells_from_src((ROOT / "notebooks" / "src" / "v8_tabformer_body.py").read_text())
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nbformat.write(nb, a.out)
    print(f"wrote {a.out}: {len(nb.cells)} cells")


if __name__ == "__main__":
    main()
