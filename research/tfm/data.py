"""Turn IBM TabFormer's credit-card transactions (Altman, 2019; 24.4M transactions, 2,000 synthetic users) into tokens.

Each transaction becomes 8 field tokens, each field with its own slice of one shared vocabulary:

  amount        sign + log-scale bin (4 bins per doubling, 64 per sign)
  hour          0-23
  gap           time since the same user's previous transaction, log-scale bins (first transaction: its own bin)
  use_chip      swipe / chip / online
  mcc           merchant category code (most frequent 127 + other)
  merchant      merchant id (most frequent 4,095 + other)
  state         merchant state (most frequent 63, blank = online among them, + other)
  errors        error string (most frequent 31, blank = none among them, + other)

Each user's transactions are sorted by time. Users with id % 10 == 0 (200 users) are held out for validation and the
fraud probe. "Is Fraud?" is stored separately and never fed to the model.
"""
import glob
import json
import os
import tarfile
import urllib.request

import numpy as np

FIELDS = ["amount", "hour", "gap", "use_chip", "mcc", "merchant", "state", "errors"]
TOP = {"mcc": 127, "merchant": 4095, "state": 63, "errors": 31}
GITHUB_LFS = "https://media.githubusercontent.com/media/IBM/TabFormer/main/data/credit_card/transactions.tgz"
VERSION = "f8v1"


def find_csv(search_dirs=(), env="TFM_CSV"):
    """The raw CSV: $TFM_CSV, else the largest *transaction*.csv under the search dirs (e.g. a Kaggle input)."""
    if os.environ.get(env):
        return os.environ[env]
    hits = []
    for d in search_dirs:
        for p in glob.glob(os.path.join(d, "**", "*.csv"), recursive=True):
            if "transaction" in os.path.basename(p).lower() and os.path.getsize(p) > 50e6:
                hits.append(p)
    return max(hits, key=os.path.getsize) if hits else None


def download_csv(dest_dir):
    """Download from IBM's GitHub repository (Git LFS, ~280 MB). Needs internet."""
    os.makedirs(dest_dir, exist_ok=True)
    tgz = os.path.join(dest_dir, "transactions.tgz")
    if not os.path.exists(tgz):
        print("downloading TabFormer from GitHub (~280 MB) ...", flush=True)
        urllib.request.urlretrieve(GITHUB_LFS, tgz)
    with tarfile.open(tgz) as t:
        name = [m for m in t.getmembers() if m.name.endswith(".csv")][0]
        t.extract(name, dest_dir)
    return os.path.join(dest_dir, name.name)


def _norm_cols(cols):
    return {c: c.strip().lower().replace("?", "").replace(" ", "_") for c in cols}


def prepare(csv_path, root, max_users=None, chunk_rows=1_000_000, val_mod=10, search_dirs=()):
    """Tokenize once into root/<data_id>/; reuse an existing (or Kaggle-input) copy. Returns (data_id, meta).

    Streams the CSV in chunks with compact dtypes; peak memory is about 3 GB for the full 24.4M transactions.
    """
    import pandas as pd

    data_id = f"tabformer_{VERSION}" + (f"_u{max_users}" if max_users else "")
    out = os.path.join(root, data_id)
    if os.path.exists(os.path.join(out, "meta.json")):
        return data_id, json.load(open(os.path.join(out, "meta.json")))
    for d in search_dirs:                                  # a prepared copy attached as an input
        for m in glob.glob(os.path.join(d, "**", data_id, "meta.json"), recursive=True):
            src = os.path.dirname(m)
            os.makedirs(out, exist_ok=True)
            for f in os.listdir(src):
                if not os.path.exists(os.path.join(out, f)):
                    os.symlink(os.path.join(src, f), os.path.join(out, f))
            print(f"reusing prepared data from {src}")
            return data_id, json.load(open(m))
    if csv_path is None:
        raise FileNotFoundError("TabFormer CSV not found: attach the Kaggle dataset 'ealtman2019/credit-card-transactions', "
                                "set TFM_CSV, or allow download_csv()")
    print(f"tokenizing {csv_path} ...", flush=True)
    header = pd.read_csv(csv_path, nrows=0).columns
    names = _norm_cols(header)
    want = {"user": "int32", "year": "int16", "month": "int8", "day": "int8", "time": "str", "amount": "str",
            "use_chip": "category", "merchant_name": "int64", "merchant_state": "category", "mcc": "int32",
            "errors": "category", "is_fraud": "category"}
    missing = set(want) - set(names.values())
    if missing:
        raise ValueError(f"CSV is missing columns {sorted(missing)}; found {list(header)}")
    inv = {v: k for k, v in names.items()}
    dtypes = {inv[k]: v for k, v in want.items()}
    raw = {k: [] for k in ("user", "minutes", "amount", "hour", "use_chip", "mcc", "merchant", "state", "errors", "fraud")}
    cats = {"use_chip": {}, "state": {}, "errors": {}}
    carry = None
    reader = pd.read_csv(csv_path, chunksize=chunk_rows, usecols=list(dtypes), dtype=dtypes, keep_default_na=False)
    done = False
    for chunk in reader:
        chunk = chunk.rename(columns=names)
        if carry is not None:
            chunk = pd.concat([carry, chunk], ignore_index=True)
        last_user = chunk["user"].iloc[-1]
        carry = chunk[chunk["user"] == last_user]           # a user may continue in the next chunk
        chunk = chunk[chunk["user"] != last_user]
        if max_users is not None:
            if chunk["user"].min() >= max_users:
                carry, done = None, True
            chunk = chunk[chunk["user"] < max_users]
        _consume(chunk, raw, cats)
        if done:
            break
    if carry is not None and (max_users is None or carry["user"].iloc[0] < max_users):
        _consume(carry, raw, cats)
    a = {}
    for k in list(raw):
        a[k] = np.concatenate(raw.pop(k))
    order = np.lexsort((a["minutes"], a["user"]))           # by user, then time (the file is ordered by user and card)
    for k in a:
        a[k] = a[k][order]
    del order
    n = len(a["user"])
    same = np.r_[False, a["user"][1:] == a["user"][:-1]]
    gap_h = np.r_[0, np.diff(a["minutes"].astype(np.int64))].astype(np.float32) / 60.0
    gap_tok = np.where(same, 1 + np.minimum(30, (3 * np.log2(1 + np.maximum(gap_h, 0))).astype(np.int64)), 0)
    del gap_h, same
    amt = a.pop("amount")
    amt_tok = np.minimum(63, (4 * np.log2(1 + np.abs(amt))).astype(np.int64)) + 64 * (amt < 0)
    del amt
    is_val = (a["user"] % val_mod) == 0
    sizes = {"amount": 128, "hour": 24, "gap": 32, "use_chip": max(1, len(cats["use_chip"]))}
    for f in TOP:
        sizes[f] = TOP[f] + 1
    offsets, off = {}, 0
    for f in FIELDS:
        offsets[f] = off
        off += sizes[f]
    vocab = off
    assert vocab < 65535
    tok = np.empty((n, len(FIELDS)), dtype=np.uint16)
    tok[:, 0] = amt_tok + offsets["amount"]
    del amt_tok
    tok[:, 1] = a.pop("hour").astype(np.int64) + offsets["hour"]
    tok[:, 2] = gap_tok + offsets["gap"]
    del gap_tok
    tok[:, 3] = a.pop("use_chip").astype(np.int64) + offsets["use_chip"]
    top_values = {}
    for col, f in ((4, "mcc"), (5, "merchant"), (6, "state"), (7, "errors")):
        x = a.pop(f)
        vals, inverse = np.unique(x, return_inverse=True)
        counts = np.bincount(inverse[~is_val], minlength=len(vals))     # frequency on TRAIN users only
        rank = np.full(len(vals), TOP[f], dtype=np.int64)
        top = np.argsort(-counts, kind="stable")[:TOP[f]]
        top = top[counts[top] > 0]
        rank[top] = np.arange(len(top))
        tok[:, col] = rank[inverse] + offsets[f]
        if f in ("state", "errors"):
            names_ = {v: k for k, v in cats[f].items()}
            top_values[f] = [names_[int(vals[i])] for i in top[:20]]
        else:
            top_values[f] = [str(vals[i]) for i in top[:20]]
        del x, vals, inverse
    os.makedirs(out, exist_ok=True)
    meta = dict(data_id=data_id, source=os.path.basename(csv_path), fields=FIELDS, fields_per_txn=len(FIELDS),
                field_sizes=sizes, field_offsets=offsets, vocab=vocab, version=VERSION, val_rule=f"user % {val_mod} == 0",
                cats={k: list(v.keys()) for k, v in cats.items()}, top_values=top_values)
    for split, mask in (("train", ~is_val), ("val", is_val)):
        users = a["user"][mask]
        _, counts = np.unique(users, return_counts=True)       # users are sorted, so counts follow user order
        tok[mask].tofile(os.path.join(out, f"{split}.bin"))
        a["fraud"][mask].astype(np.uint8).tofile(os.path.join(out, f"{split}_fraud.bin"))
        np.save(os.path.join(out, f"{split}_count.npy"), counts.astype(np.int64))
        meta[f"n_{split}_users"] = int(len(counts))
        meta[f"n_{split}_txn"] = int(mask.sum())
        meta[f"n_{split}"] = int(mask.sum()) * len(FIELDS)
        meta[f"fraud_{split}"] = int(a["fraud"][mask].sum())
    json.dump(meta, open(os.path.join(out, "meta.json"), "w"), indent=1)
    print(f"{data_id}: {meta['n_train_txn']:,} train / {meta['n_val_txn']:,} val transactions, vocab {vocab}", flush=True)
    return data_id, meta


def _codes(series, mapping):
    """Category codes that are stable across chunks."""
    cat = series.astype("category")
    lut = np.array([mapping.setdefault(c, len(mapping)) for c in cat.cat.categories], dtype=np.int16)
    return lut[cat.cat.codes.values]


def _consume(df, raw, cats):
    import pandas as pd

    if df.empty:
        return
    days = pd.to_datetime(pd.DataFrame({"year": df["year"], "month": df["month"], "day": df["day"]})).values
    days = days.astype("datetime64[D]").astype(np.int64)
    t = df["time"].str
    hh = t.slice(0, 2).astype(np.int32).values
    mm = t.slice(3, 5).astype(np.int32).values
    raw["user"].append(df["user"].values.astype(np.int32))
    raw["minutes"].append((days * 1440 + hh * 60 + mm).astype(np.int32))
    raw["amount"].append(df["amount"].str.replace("$", "", regex=False).astype(np.float32).values)
    raw["hour"].append(hh.astype(np.int8))
    raw["use_chip"].append(_codes(df["use_chip"], cats["use_chip"]))
    raw["state"].append(_codes(df["merchant_state"], cats["state"]))
    raw["errors"].append(_codes(df["errors"], cats["errors"]))
    raw["mcc"].append(df["mcc"].values.astype(np.int32))
    raw["merchant"].append(df["merchant_name"].values.astype(np.int64))
    raw["fraud"].append((df["is_fraud"].astype(str).str.strip().str.lower() == "yes").values.astype(np.uint8))


def decode(tokens, meta):
    """Human-readable fields of one transaction's 8 tokens (for sanity checks)."""
    out = {}
    for f, t in zip(meta["fields"], tokens):
        out[f] = int(t) - meta["field_offsets"][f]
    return out
