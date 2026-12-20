# Running on Kaggle

The notebook `notebooks/completep_muon_transfer.ipynb` is self-contained: it writes the `cpmuon` package itself, so you
can upload just the `.ipynb`.

## Start a run

1. Upload the notebook (Kaggle → Create → Notebook → File → Import notebook).
2. Settings: **Accelerator → GPU T4 ×2**, **Internet → On** (needed to stream FineWeb-edu).
3. To reuse earlier runs, **Add Input → Notebook Output Files** and pick the previous version's output. The notebook
   finds every `cache.jsonl` and prepared dataset under `/kaggle/input` and skips runs it has already done.
4. **Save Version → Save & Run All (Commit).** This runs on Kaggle's servers. You can close the laptop. Sessions are
   capped at 12 h.
5. Check the time estimate printed before each block in the log (first one within ~15 min). If the total is much over
   10 h, cancel and trim the profile (`wide_widths`, `lr_grid`, `challengers`) before committing again.

## Collect results

1. When the version finishes, open it (the version number next to Save Version) → **Output** → download
   `results_kaggle.zip`.
2. Add it to the repo:

   ```bash
   unzip results_kaggle.zip -d results/YYYY-MM-DD_<version>_kaggle_<data>/
   rm -rf results/YYYY-MM-DD_<version>_kaggle_<data>/cpmuon_code   # the code is already in git
   ```

3. Add an entry to `docs/experiment_log.md` (newest first) and update the results table in `README.md`.
4. Commit: `git add results docs README.md && git commit -m "Add <version> results"`.

## Resuming after a timeout

Each version's `cache.jsonl` holds only the runs from that session. If a run took several sessions, add **all** of
the earlier outputs as inputs. Timed-out commits may not keep their output files, so keep each session under ~11 h.

## Profiles

| Profile | Hardware | Precision | Use |
|---|---|---|---|
| `smoke` | CPU | fp32 | pipeline check (minutes) |
| `kaggle` | 2× T4 or other pre-Ampere | fp32 | the main results so far |
| `standard` / `full` | Ampere/Hopper | bf16 | larger widths, longer runs, 3 seeds |

The profile is picked automatically from the hardware; override with the `CPM_PROFILE` environment variable. Use
`CPM_DATA_SOURCE` to train on your own corpus (`.txt` or `jsonl:/path`).

## v8 (TabFormer)

1. Create a new Kaggle notebook and upload `notebooks/v8_tabformer_law_test.ipynb` (*File → Import Notebook*).
2. *Add Input* → search **credit card transactions** → add the dataset by **ealtman2019** ("Credit Card
   Transactions", IBM TabFormer). Alternatively turn *Internet* on; the notebook then downloads the data from IBM's
   GitHub (~280 MB).
3. *Settings → Accelerator → GPU T4 ×2*.
4. *Save Version → Save & Run All (Commit)*. Data preparation takes a few minutes; the measured time estimate for each
   block is printed before it runs. Total about 27 GPU-hours (~14 h on 2× T4): it will stop at Kaggle's 12-hour limit.
5. Resume: *Add Input → Notebook Output Files* → the version that stopped. *Save & Run All* again. Finished runs and the
   prepared data are picked up from the input.
6. Download `results_kaggle.zip` and file it under `results/<date>_v8_kaggle_tabformer/` with a `NOTES.md`.
   `predictions_scored.json` holds the verdicts.
