import json
import os

import numpy as np
import torch

DATA_ROOT = os.environ.get("TFM_DATA_ROOT", "data")
DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"


def set_device(dev):
    global DEVICE
    DEVICE = dev
    if dev.startswith("cuda"):
        torch.cuda.set_device(torch.device(dev))
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True


def use_bf16():
    """bf16 only on GPUs with native bf16 (sm_80+). T4 runs fp32."""
    return DEVICE.startswith("cuda") and torch.cuda.get_device_capability(torch.device(DEVICE))[0] >= 8


def autocast():
    return torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16())


_D = {}


def load_data(data_id):
    """Prepared TabFormer data: tokens per split (uint16, 8 per transaction), per-user transaction counts and offsets,
    and the fraud label of every transaction (uint8, never fed to the model)."""
    if data_id not in _D:
        d = os.path.join(DATA_ROOT, data_id)
        meta = json.load(open(os.path.join(d, "meta.json")))
        D = dict(meta)
        for split in ("train", "val"):
            D[split] = np.memmap(os.path.join(d, f"{split}.bin"), dtype=np.uint16, mode="r")
            D[f"{split}_fraud"] = np.memmap(os.path.join(d, f"{split}_fraud.bin"), dtype=np.uint8, mode="r")
            D[f"{split}_count"] = np.load(os.path.join(d, f"{split}_count.npy"))
            D[f"{split}_first"] = np.concatenate([[0], np.cumsum(D[f"{split}_count"])[:-1]]).astype(np.int64)
        _D[data_id] = D
    return _D[data_id]


_CUM = {}


def _cum_starts(data_id, split, block_size):
    """Cumulative count of valid window starts per user: a window is block_size+1 tokens inside one user's history,
    starting on a transaction boundary."""
    key = (data_id, split, block_size)
    if key not in _CUM:
        D = load_data(data_id)
        F = D["fields_per_txn"]
        need = -(-(block_size + 1) // F)            # transactions spanned by block_size + 1 tokens
        valid = np.maximum(0, D[f"{split}_count"] - need + 1)
        _CUM[key] = np.concatenate([[0], np.cumsum(valid)]).astype(np.int64)
    return _CUM[key]


def get_batch(data_id, split, batch_size, block_size, gen):
    D = load_data(data_id)
    F = D["fields_per_txn"]
    cum = _cum_starts(data_id, split, block_size)
    r = torch.randint(int(cum[-1]), (batch_size,), generator=gen).numpy()
    u = np.searchsorted(cum, r, side="right") - 1
    start = (D[f"{split}_first"][u] + (r - cum[u])) * F
    chunk = torch.from_numpy(D[split][start[:, None] + np.arange(block_size + 1)].astype(np.int64))
    x, y = chunk[:, :-1], chunk[:, 1:]
    if DEVICE.startswith("cuda"):
        return x.pin_memory().to(DEVICE, non_blocking=True), y.pin_memory().to(DEVICE, non_blocking=True)
    return x.to(DEVICE), y.to(DEVICE)
