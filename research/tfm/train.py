"""Training jobs for the TabFormer study, built on the public cpmuon library."""
import math
import time

import numpy as np
import torch

import cpmuon
from cpmuon.models import GPT, GPTConfig

from . import common

DEFAULTS = dict(kind="train", param="completep", alpha=1.0, rule="mup", opt="muon", wd=0.1, seed=0, grad_clip=1.0,
                warmup_frac=0.1, final_frac=0.1, mv="muon")


def scaling_of(s):
    return cpmuon.Scaling(width=s["width"], depth=s["depth"], base_width=s["base_width"], base_depth=s["base_depth"],
                          param=s["param"], alpha=s["alpha"], width_rule=s["rule"])


def make_model(s):
    cfg = GPTConfig(vocab_size=common.load_data(s["data"])["vocab"], block_size=s["block_size"], head_dim=s["head_dim"])
    return GPT(cfg, scaling_of(s))


@torch.no_grad()
def eval_loss(model, s, split="val", seed=1234):
    model.eval()
    gen = torch.Generator().manual_seed(seed)
    ls = []
    for _ in range(s["eval_iters"]):
        x, y = common.get_batch(s["data"], split, s["batch_size"], s["block_size"], gen)
        with common.autocast():
            ls.append(model(x, y)[1].item())
    model.train()
    return float(np.mean(ls))


def train(spec, keep_model=False):
    s = {**DEFAULTS, **spec}
    torch.manual_seed(s["seed"])
    model = make_model(s).to(common.DEVICE)
    sc = model.scaling
    opt = cpmuon.make_optimizer(model, sc, lr=s["lr"], optimizer=s["opt"], weight_decay=s["wd"],
                                betas=(0.9, s.get("adam_b2", 0.95)), variant=s["mv"])
    gen = torch.Generator().manual_seed(10_000 + s["seed"])
    diverged, steps, t0 = False, s["steps"], time.time()
    curve = []
    for it in range(steps):
        opt.set_base_lr(cpmuon.warmup_cosine(it, steps, s["lr"], s["warmup_frac"], s["final_frac"]))
        x, y = common.get_batch(s["data"], "train", s["batch_size"], s["block_size"], gen)
        with common.autocast():
            _, loss = model(x, y)
        if it % 10 == 0 or it == steps - 1:
            lv = loss.item()
            if not math.isfinite(lv) or lv > 20:
                diverged = True
                break
            if it % max(1, steps // 20) == 0:
                curve.append((it, lv))
        loss.backward()
        if s["grad_clip"]:
            torch.nn.utils.clip_grad_norm_(model.parameters(), s["grad_clip"])
        opt.step()
        opt.zero_grad(set_to_none=True)
    val = float("nan") if diverged else eval_loss(model, s)
    if not math.isfinite(val):
        diverged, val = True, float("nan")
    seen = float("nan") if diverged else eval_loss(model, s, split="train", seed=10_000 + s["seed"])
    out = dict(val_loss=val, train_loss=seen, diverged=diverged, curve=curve, train_seconds=time.time() - t0,
               n_params=sum(p.numel() for p in model.parameters()))
    if keep_model:
        out["model"] = model
    return out


# ----------------------------------------------------------------------------------------------- fraud probe
def _average_precision(y, s):
    order = np.argsort(-s, kind="stable")
    y = y[order]
    tp = np.cumsum(y)
    prec = tp / np.arange(1, len(y) + 1)
    return float((prec * y).sum() / max(1, y.sum()))


def _auroc(y, s):
    order = np.argsort(s, kind="stable")
    ranks = np.empty(len(s))
    ranks[order] = np.arange(1, len(s) + 1)
    pos = y == 1
    n1, n0 = pos.sum(), (~pos).sum()
    return float((ranks[pos].sum() - n1 * (n1 + 1) / 2) / max(1, n1 * n0))


def probe_examples(data_id, block_size, n_neg=20000, seed=0):
    """Held-out-user windows of block_size tokens ending on a transaction: every fraud and n_neg random non-fraud.
    Returns token windows, labels and a per-example user split (probe-train vs probe-test users)."""
    D = common.load_data(data_id)
    F = D["fields_per_txn"]
    W = block_size // F
    counts, first, fraud = D["val_count"], D["val_first"], np.asarray(D["val_fraud"])
    rng = np.random.default_rng(seed)
    ends, users = [], []
    for u, (c, f0) in enumerate(zip(counts, first)):
        if c >= W:
            idx = np.arange(f0 + W - 1, f0 + c)
            ends.append(idx)
            users.append(np.full(len(idx), u))
    ends, users = np.concatenate(ends), np.concatenate(users)
    lab = fraud[ends].astype(np.int64)
    pos = np.flatnonzero(lab == 1)
    neg = rng.choice(np.flatnonzero(lab == 0), size=min(n_neg, int((lab == 0).sum())), replace=False)
    pick = np.sort(np.concatenate([pos, neg]))
    e, u, y = ends[pick], users[pick], lab[pick]
    start = (e - W + 1) * F
    X = np.asarray(D["val"])[start[:, None] + np.arange(W * F)].astype(np.int64)
    test_user = (u % 2) == 1
    return X, y, test_user


@torch.no_grad()
def features(model, X, batch=256):
    model.eval()
    out = []
    F = 8
    for i in range(0, len(X), batch):
        x = torch.from_numpy(X[i:i + batch]).to(common.DEVICE)
        with common.autocast():
            h = model.hidden_states(x)[:, -F:, :].float().mean(1)        # the last transaction's 8 positions
        out.append(h.cpu())
    model.train()
    return torch.cat(out).numpy()


def logistic_probe(Z, y, test_mask, l2=1e-3, iters=200):
    """Standardized features, L2 logistic regression with LBFGS; AP and AUROC on held-out users."""
    Ztr, Zte, ytr, yte = Z[~test_mask], Z[test_mask], y[~test_mask], y[test_mask]
    mu, sd = Ztr.mean(0), Ztr.std(0) + 1e-6
    A = torch.from_numpy(((Ztr - mu) / sd).astype(np.float32))
    B = torch.from_numpy(((Zte - mu) / sd).astype(np.float32))
    t = torch.from_numpy(ytr.astype(np.float32))
    w = torch.zeros(A.shape[1], requires_grad=True)
    b = torch.zeros(1, requires_grad=True)
    pos_w = float((1 - t).sum() / max(1.0, float(t.sum())))
    opt = torch.optim.LBFGS([w, b], max_iter=iters, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(A @ w + b, t, pos_weight=torch.tensor(pos_w))
        loss = loss + l2 * w.pow(2).sum()
        loss.backward()
        return loss
    opt.step(closure)
    with torch.no_grad():
        s = (B @ w + b).numpy()
    return dict(ap=_average_precision(yte, s), auroc=_auroc(yte, s), n_test=int(len(yte)), n_test_pos=int(yte.sum()),
                test_prevalence=float(yte.mean()))


def run_probe(model, s, n_neg=20000):
    X, y, test = probe_examples(s["data"], s["block_size"], n_neg=n_neg)
    return logistic_probe(features(model, X), y, test)
