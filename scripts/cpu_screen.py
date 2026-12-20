"""Small CPU screen for optimizer variants (no GPU needed).

Usage (from the repo root, after preparing a dataset with cpmuon.data.prepare into ./data):
    python scripts/cpu_screen.py <tag> '<json spec overrides>' '<json list of log2 LRs>' '<json list of seeds>'
    python scripts/cpu_screen.py normuon '{"mv": "normuon"}' '[-6,-5,-4]' '[0,1,2]'

Results append to res_<tag>.jsonl and resume if interrupted. BASE below matches the 2026-12-07 Gutenberg screen.
"""
import sys, json, time, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
torch.set_num_threads(2)
from cpmuon import common
from cpmuon.train import train
common.DATA_ROOT = 'data'
BASE = dict(data='custom-gutenberg_bpe4096_4M', block_size=128, batch_size=16, head_dim=32, eval_iters=25,
            base_width=64, base_depth=2, width=128, depth=4, steps=500)
def run(tag, lrs, seeds=(0,), **kw):
    out = f'res_{tag}.jsonl'
    done = set()
    if os.path.exists(out):
        for l in open(out): r = json.loads(l); done.add((r['lr'], r['seed']))
    for lr in lrs:
        for sd in seeds:
            if (lr, sd) in done: continue
            t = time.time()
            r = train(dict(BASE, lr=lr, seed=sd, **kw))
            rec = dict(tag=tag, lr=lr, seed=sd, val=r['val_loss'], train=r['train_loss'], sec=time.time()-t, **kw)
            open(out, 'a').write(json.dumps(rec) + '\n'); print(rec, flush=True)
if __name__ == '__main__':
    tag = sys.argv[1]; kw = json.loads(sys.argv[2]) if len(sys.argv) > 2 else {}
    lrs = [2.0**e for e in json.loads(sys.argv[3])] if len(sys.argv) > 3 else [2.0**e for e in (-7, -6, -5, -4)]
    seeds = json.loads(sys.argv[4]) if len(sys.argv) > 4 else [0]
    run(tag, lrs, seeds, **kw)
