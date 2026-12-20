import os, json
import numpy as np
import torch

DATA_ROOT = os.environ.get("CPM_DATA_ROOT", "data")
DEVICE = "cuda:0" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")

def set_device(dev):
    global DEVICE
    DEVICE = dev
    if dev.startswith("cuda"):
        torch.cuda.set_device(torch.device(dev))
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

def use_bf16():
    """bf16 only where the GPU has native bf16 tensor cores (Ampere, sm_80, or newer). T4/P100/V100 run fp32."""
    return DEVICE.startswith("cuda") and torch.cuda.get_device_capability(torch.device(DEVICE))[0] >= 8

def autocast():
    return torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16())

_D = {}
def load_data(data_id):
    """Tokenized corpus prepared by cpmuon.data: DATA_ROOT/<data_id>/{train,val}.bin (uint16) + meta.json."""
    if data_id not in _D:
        d = os.path.join(DATA_ROOT, data_id)
        meta = json.load(open(os.path.join(d, "meta.json")))
        _D[data_id] = dict(meta, train=np.fromfile(os.path.join(d, "train.bin"), dtype=np.uint16),
                           val=np.fromfile(os.path.join(d, "val.bin"), dtype=np.uint16))
    return _D[data_id]

def get_batch(data_id, split, batch_size, block_size, gen):
    arr = load_data(data_id)[split]
    ix = torch.randint(len(arr) - block_size - 1, (batch_size,), generator=gen).numpy()
    chunk = torch.from_numpy(arr[ix[:, None] + np.arange(block_size + 1)].astype(np.int64))
    x, y = chunk[:, :-1], chunk[:, 1:]
    if DEVICE.startswith("cuda"):
        return x.pin_memory().to(DEVICE, non_blocking=True), y.pin_memory().to(DEVICE, non_blocking=True)
    return x.to(DEVICE), y.to(DEVICE)