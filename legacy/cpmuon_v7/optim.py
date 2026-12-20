import math
import torch
from . import common

@torch.no_grad()
def newton_schulz5(G, steps=5, eps=1e-7):
    """Quintic Newton-Schulz orthogonalisation; G may be (m, n) or batched (k, m, n)."""
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.bfloat16() if (G.is_cuda and common.use_bf16()) else G.float()
    transposed = X.size(-2) > X.size(-1)
    if transposed: X = X.mT
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + eps)
    for _ in range(steps):
        A = X @ X.mT
        X = a * X + (b * A + c * A @ A) @ X
    if transposed: X = X.mT
    return X.to(G.dtype)


# Polar Express (Amsel et al., arXiv 2505.16932, Alg. 1): a different optimal quintic per iteration.
_PE = [(8.28721201814563, -23.595886519098837, 17.300387312530933),
       (4.107059111542203, -2.9478499167379106, 0.5448431082926601),
       (3.9486908534822946, -2.908902115962949, 0.5518191394370137),
       (3.3184196573706015, -2.488488024314874, 0.51004894012372),
       (2.300652019954817, -1.6689039845747493, 0.4188073119525673)]
PE_COEFFS = [(a / 1.01, b / 1.01**3, c / 1.01**5) for a, b, c in _PE]

@torch.no_grad()
def polar_express(G, eps=1e-7):
    X = G.bfloat16() if (G.is_cuda and common.use_bf16()) else G.float()
    transposed = X.size(-2) > X.size(-1)
    if transposed: X = X.mT
    X = X / (X.norm(dim=(-2, -1), keepdim=True) * 1.01 + eps)
    for a, b, c in PE_COEFFS:
        A = X @ X.mT
        X = a * X + (b * A + c * A @ A) @ X
    if transposed: X = X.mT
    return X.to(G.dtype)

MUON_VARIANTS = {            # name -> (orthogonaliser, NorMuon beta2 or None)
    "muon":        ("jordan", None),
    "pe":          ("pe", None),
    "normuon":     ("jordan", 0.95),
    "normuon_pe":  ("pe", 0.95),
}


class MuonAdamW(torch.optim.Optimizer):
    """Groups carry: use_muon, lr_scale, weight_decay, eps, split (row blocks orthogonalised separately), name."""
    def __init__(self, groups, lr=1e-3, momentum=0.95, nesterov=True, ns_steps=5, betas=(0.9, 0.95),
                 eps=1e-8, rms_match=0.2, track=False):
        defaults = dict(lr=lr, lr_scale=1.0, weight_decay=0.0, use_muon=False, momentum=momentum, nesterov=nesterov,
                        ns_steps=ns_steps, betas=betas, eps=eps, rms_match=rms_match, split=1, name="", variant="muon")
        super().__init__(groups, defaults)
        self.track, self.last_stats = track, {}

    @torch.no_grad()
    def _muon_updates(self):
        """Momentum + Nesterov for every Muon param, then ONE batched Newton-Schulz call per block shape."""
        items, by_shape = [], {}
        for g in self.param_groups:
            if not g["use_muon"]: continue
            for p in g["params"]:
                if p.grad is None: continue
                st = self.state[p]
                if "m" not in st: st["m"] = torch.zeros_like(p)
                st["m"].mul_(g["momentum"]).add_(p.grad)
                u = p.grad.add(st["m"], alpha=g["momentum"]) if g["nesterov"] else st["m"]
                blocks = u.chunk(g["split"], dim=0)
                ortho = MUON_VARIANTS[g["variant"]][0]
                for j, blk in enumerate(blocks):
                    by_shape.setdefault((tuple(blk.shape), g["ns_steps"], ortho), []).append((len(items), j, blk))
                items.append((p, g, len(blocks)))
        out = {}
        for (shape, ns, ortho), lst in by_shape.items():
            X = torch.stack([b for _, _, b in lst])
            O = polar_express(X) if ortho == "pe" else newton_schulz5(X, ns)
            for k, (i, j, _) in enumerate(lst):
                out[(i, j)] = O[k]
        upd = {}
        for i, (p, g, nb) in enumerate(items):
            b2 = MUON_VARIANTS[g["variant"]][1]
            blocks = []
            for j in range(nb):
                O = out[(i, j)]
                if b2 is None:                       # Muon / Kimi scaling: 0.2*sqrt(max(m,n)) * O
                    blocks.append(O * (g["rms_match"] * math.sqrt(max(O.shape))))
                else:                                # NorMuon (arXiv 2510.05491): per-output-neuron second moment
                    st = self.state[p]
                    key = f"v{j}"
                    if key not in st: st[key] = torch.zeros(O.shape[0], 1, device=O.device, dtype=torch.float32)
                    Of = O.float()
                    st[key].lerp_(Of.square().mean(dim=1, keepdim=True), 1 - b2)
                    On = Of / (st[key].sqrt() + 1e-8)
                    On = On * (g["rms_match"] * math.sqrt(On.numel()) / (On.norm() + 1e-7))   # RMS exactly 0.2
                    blocks.append(On.to(p.dtype))
            upd[p] = torch.cat(blocks, dim=0)
        return upd

    @torch.no_grad()
    def step(self):
        stats = {}
        muon_upd = self._muon_updates()
        for g in self.param_groups:
            lr, wd = g["lr"], g["weight_decay"]
            sq, num = 0.0, 0
            for p in g["params"]:
                if p.grad is None: continue
                st, grad = self.state[p], p.grad
                if g["use_muon"]:
                    upd = muon_upd[p]
                else:
                    if "step" not in st:
                        st["step"], st["m"], st["v"] = 0, torch.zeros_like(p), torch.zeros_like(p)
                    st["step"] += 1
                    b1, b2 = g["betas"]
                    st["m"].lerp_(grad, 1 - b1)
                    st["v"].mul_(b2).addcmul_(grad, grad, value=1 - b2)
                    upd = (st["m"] / (1 - b1 ** st["step"])) / ((st["v"] / (1 - b2 ** st["step"])).sqrt() + g["eps"])
                if wd: p.mul_(1 - lr * wd)
                p.add_(upd, alpha=-lr)
                if self.track:
                    sq += float(upd.float().pow(2).sum()); num += upd.numel()
            if self.track and num: stats[g["name"]] = math.sqrt(sq / num)
        self.last_stats = stats


def param_groups_of(model):
    groups = {k: [] for k in ["emb", "hidden_ln", "hidden_qkv", "hidden_w", "hidden_bias", "final_ln"]}
    seen = set()
    for n, p in model.named_parameters():
        if id(p) in seen: continue
        seen.add(id(p))
        if n in ("transformer.wte.weight", "transformer.wpe.weight", "lm_head.weight"): groups["emb"].append(p)
        elif ".ln_" in n and ".ln_f." not in n: groups["hidden_ln"].append(p)
        elif n.endswith("c_attn.weight"): groups["hidden_qkv"].append(p)
        elif n.endswith(("c_fc.weight", "c_proj.weight")): groups["hidden_w"].append(p)
        elif n.endswith(("c_attn.bias", "c_fc.bias", "c_proj.bias")): groups["hidden_bias"].append(p)
        elif ".ln_f." in n: groups["final_ln"].append(p)
        else: raise ValueError(f"unhandled parameter {n}")
    return groups


def build_optimizer(model, opt="muon", wd=0.1, adam_eps=1e-8, betas=(0.9, 0.95), muon_width_rule="adam_table", track=False,
                    muon_variant="muon"):
    cfg, groups, muon = model.cfg, param_groups_of(model), opt == "muon"
    if cfg.mup:
        depth_lr = cfg.depth_lr
        alpha = cfg.alpha if cfg.param == "completep" else 0.0
        emb_eps = adam_eps / cfg.m_d
        hid_eps = adam_eps / cfg.m_d * cfg.depth_mult ** (-alpha)
        if muon: w = {"adam_table": 1.0 / cfg.m_d, "spectral": 1.0 / math.sqrt(cfg.m_d)}[muon_width_rule]
        else:    w = 1.0 / cfg.m_d
        hidden = dict(lr_scale=w * depth_lr, weight_decay=wd / w, eps=hid_eps, use_muon=muon, variant=muon_variant)
        spec = {
            "emb":         dict(lr_scale=1.0,      weight_decay=wd,  eps=emb_eps, use_muon=False),
            "hidden_ln":   dict(lr_scale=depth_lr, weight_decay=0.0, eps=hid_eps, use_muon=False),
            "hidden_qkv":  dict(hidden, split=3 if muon else 1),
            "hidden_w":    dict(hidden),
            "hidden_bias": dict(lr_scale=depth_lr, weight_decay=0.0, eps=hid_eps, use_muon=False),
            "final_ln":    dict(lr_scale=1.0,      weight_decay=0.0, eps=emb_eps, use_muon=False),
        }
    else:   # standard parameterization
        spec = {k: dict(lr_scale=1.0, weight_decay=0.0, eps=adam_eps, use_muon=False) for k in groups}
        spec["emb"]["weight_decay"] = wd
        for k in ("hidden_qkv", "hidden_w"):
            spec[k] = dict(lr_scale=1.0, weight_decay=wd, eps=adam_eps, use_muon=muon, split=3 if (muon and k == "hidden_qkv") else 1,
                           variant=muon_variant)
    return MuonAdamW([dict(params=ps, name=k, **spec[k]) for k, ps in groups.items() if ps], betas=betas, eps=adam_eps, track=track)