import math, copy, time
import numpy as np
import torch
from torch.func import functional_call, jvp
from . import common
from .model import Cfg, GPT
from .optim import build_optimizer

DEFAULTS = dict(kind="train", param="completep", alpha=1.0, rule="adam_table", opt="muon", wd=0.1, seed=0,
                log_every=0, grad_clip=1.0, warmup_frac=0.1, final_frac=0.1)

def make_cfg(s):
    return Cfg(n_layer=s["depth"], n_embd=s["width"], head_dim=s["head_dim"], block_size=s["block_size"],
               vocab_size=common.load_data(s["data"])["vocab"], param=s["param"], alpha=s["alpha"],
               base_width=s["base_width"], base_depth=s["base_depth"])

def lr_at(it, steps, peak, warmup_frac=0.1, final_frac=0.1):
    w = max(1, int(warmup_frac * steps))
    if it < w: return peak * (it + 1) / w
    r = (it - w) / max(1, steps - w)
    return peak * (final_frac + (1 - final_frac) * 0.5 * (1 + math.cos(math.pi * r)))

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
    model = GPT(make_cfg(s)).to(common.DEVICE)
    init_state = {k: v.detach().clone() for k, v in model.state_dict().items()} if keep_model else None
    optim = build_optimizer(model, opt=s["opt"], wd=s["wd"], muon_width_rule=s["rule"],
                            betas=(0.9, s.get("adam_b2", 0.95)), muon_variant=s.get("mv", "muon"))
    if s.get("wd_mode", "coupled") == "indep":
        # v7: LR-independent decay on hidden matrices, scaled 1/m_d (Qiu et al., arXiv 2512.05620). Per-step decay
        # factor = wd_ind / m_d * schedule(t); with the group lr = peak(t) * lr_scale this is weight_decay below.
        for g in optim.param_groups:
            if g["name"] in ("hidden_qkv", "hidden_w"):
                g["weight_decay"] = s["wd_ind"] / (model.cfg.m_d * s["lr"] * g["lr_scale"])
    gen = torch.Generator().manual_seed(10_000 + s["seed"])
    hist, diverged, steps, t0 = [], False, s["steps"], time.time()
    for it in range(steps):
        peak = lr_at(it, steps, s["lr"], s["warmup_frac"], s["final_frac"])
        for g in optim.param_groups: g["lr"] = peak * g["lr_scale"]
        x, y = common.get_batch(s["data"], "train", s["batch_size"], s["block_size"], gen)
        with common.autocast():
            _, loss = model(x, y)
        log_now = s["log_every"] and (it % s["log_every"] == 0 or it == steps - 1)
        if it % 10 == 0 or it == steps - 1 or log_now:
            lv = loss.item()
            if not math.isfinite(lv) or lv > 20:
                diverged = True; break
            if log_now: hist.append(dict(step=it, train_loss=lv))
        loss.backward()
        if s["grad_clip"]: torch.nn.utils.clip_grad_norm_(model.parameters(), s["grad_clip"])
        optim.step(); optim.zero_grad(set_to_none=True)
    val = float("nan") if diverged else eval_loss(model, s)
    if not math.isfinite(val): diverged, val = True, float("nan")
    # loss on windows the model actually trained on: a large train/val gap would mean memorisation
    seen = float("nan") if diverged else eval_loss(model, s, split="train", seed=10_000 + s["seed"])
    out = dict(val_loss=val, train_loss=seen, diverged=diverged, hist=hist, train_seconds=time.time() - t0,
               n_params=sum(p.numel() for p in model.parameters()))
    if keep_model: out.update(model=model, init_state=init_state)
    return out

def coord_check(spec, steps, lr):
    s = {**DEFAULTS, **spec}
    torch.manual_seed(s["seed"])
    model = GPT(make_cfg(s)).to(common.DEVICE)
    optim = build_optimizer(model, opt=s["opt"], muon_width_rule=s["rule"], muon_variant=s.get("mv", "muon"))
    rec, cur = [], {}
    last = model.transformer.h[-1]
    hooks = [
        model.transformer.wte.register_forward_hook(lambda m, i, o: cur.__setitem__("token embedding", o.abs().mean().item())),
        last.attn.register_forward_hook(lambda m, i, o: cur.__setitem__("last attn branch", o.abs().mean().item())),
        last.mlp.register_forward_hook(lambda m, i, o: cur.__setitem__("last MLP branch", o.abs().mean().item())),
        model.transformer.ln_f.register_forward_pre_hook(lambda m, i: cur.__setitem__("residual stream (pre ln_f)", i[0].abs().mean().item())),
    ]
    gen = torch.Generator().manual_seed(77)
    for it in range(steps):
        for g in optim.param_groups: g["lr"] = lr * g["lr_scale"]
        x, y = common.get_batch(s["data"], "train", s["batch_size"], s["block_size"], gen)
        logits, loss = model(x, y)
        cur["output logits"] = logits.abs().mean().item()
        rec.append(dict(step=it, **cur))
        loss.backward(); optim.step(); optim.zero_grad(set_to_none=True)
    for h in hooks: h.remove()
    return rec

def block_nonlinearity(model, init_state, probe_x):
    """Relative distance from linearisation per block (CompleteP Fig. 6 metric), exact via forward-mode autodiff."""
    for blk in model.transformer.h: blk.attn.use_sdpa = False
    inputs = []
    hooks = [blk.register_forward_pre_hook(lambda m, i: inputs.append(i[0].detach())) for blk in model.transformer.h]
    with torch.no_grad(): model(probe_x)
    for h in hooks: h.remove()
    out, L = [], len(model.transformer.h)
    for l, blk in enumerate(model.transformer.h):
        pT = {n: p.detach().float() for n, p in blk.named_parameters()}
        p0 = {n: init_state[f"transformer.h.{l}.{n}"].float() for n in pT}
        dp = {n: pT[n] - p0[n] for n in pT}
        x = inputs[l].float()
        f = lambda params: functional_call(blk, params, (x,)) - x
        f0, jdp = jvp(f, (p0,), (dp,))
        with torch.no_grad():
            fT = f(pT)
            delta = (fT - f0).norm()
            out.append(dict(layer=l, rel_depth=(l + 0.5) / L,
                            nonlinearity=((fT - (f0 + jdp)).norm() / (delta + 1e-12)).item(),
                            rel_change=(delta / (f0.norm() + 1e-12)).item()))
    for blk in model.transformer.h: blk.attn.use_sdpa = True
    return out

def _eff_rank(s):
    p = s / s.sum(); return float(np.exp(-(p * np.log(p + 1e-12)).sum()))

def delta_w_stats(model, init_state):
    recs, spectra = [], {}
    for n, p in model.named_parameters():
        if n.startswith("transformer.h.") and n.endswith("weight") and p.dim() == 2:
            s = torch.linalg.svdvals((p.detach().float() - init_state[n].float()).cpu()).numpy()
            recs.append(dict(layer=int(n.split(".")[2]), mat=n.split(".")[-2] + "." + n.split(".")[-3],
                             eff_rank_frac=_eff_rank(s) / len(s),
                             rel_update=float(np.sqrt((s**2).sum())) / float(init_state[n].float().norm())))
            spectra[n] = (s / s[0]).tolist()
    return recs, spectra