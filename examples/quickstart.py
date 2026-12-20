"""Tune on a small proxy, then train a 4x wider, 2x deeper model with the same learning rate.

    python examples/quickstart.py          # CPU, a couple of minutes; swap batch() for your own data
"""
import torch

import cpmuon
from cpmuon.models import GPT, GPTConfig

V = 64
cfg = GPTConfig(vocab_size=V, block_size=64, head_dim=16)
gen = torch.Generator().manual_seed(0)
successors = torch.randint(0, V, (V, 3), generator=gen)      # a learnable toy language: 3 likely next tokens each


def sample(n, T=65):
    x = torch.empty(n, T, dtype=torch.long)
    x[:, 0] = torch.randint(0, V, (n,), generator=gen)
    for t in range(1, T):
        x[:, t] = successors[x[:, t - 1], torch.randint(0, 3, (n,), generator=gen)]
    return x


train_data, val_data = sample(2048), sample(64)


def batch(step, bs=16):
    rows = train_data[(step * bs) % len(train_data):][:bs]
    return rows[:, :-1], rows[:, 1:]


def train(scaling, lr, steps=80):
    torch.manual_seed(0)
    model = GPT(cfg, scaling)
    opt = cpmuon.make_optimizer(model, scaling, lr=lr)           # Muon on hidden matrices, AdamW elsewhere
    for step in range(steps):
        opt.set_base_lr(cpmuon.warmup_cosine(step, steps, lr))
        x, y = batch(step)
        _, loss = model(x, y)
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
    with torch.no_grad():
        return model(val_data[:, :-1], val_data[:, 1:])[1].item()


proxy = cpmuon.Scaling(width=32, depth=4, base_width=32, base_depth=4)   # the proxy is its own base shape
grid = [2.0 ** k for k in (-8, -7, -6, -5, -4, -3, -2)]
losses = [train(proxy, lr) for lr in grid]
for lr, l in zip(grid, losses):
    print(f"  proxy lr 2^{torch.tensor(lr).log2().item():+.0f}: val loss {l:.3f}")
best = cpmuon.optimum(grid, losses)
print(f"proxy optimum: lr = 2^{best.log2_lr:.2f}" + ("  (on the grid edge: widen it)" if best.at_edge else ""))

target = proxy.with_shape(width=128, depth=8)                  # 4x wider, 2x deeper; every multiplier follows
print(target.describe())
for lr in (best.lr / 2, best.lr, best.lr * 2):
    print(f"target val loss at lr 2^{torch.tensor(lr).log2().item():.2f}: {train(target, lr):.3f}")
