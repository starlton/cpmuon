import os, json, time, hashlib, traceback, math
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed
import torch
from . import common
from .train import DEFAULTS, train, block_nonlinearity, delta_w_stats

VERSION = "cpmuon-v3"     # bump to invalidate caches after changing training code

def spec_key(spec):
    full = {**DEFAULTS, **spec, "_v": VERSION}
    return hashlib.sha1(json.dumps(full, sort_keys=True, default=str).encode()).hexdigest()

def run_job(spec):
    t0 = time.time()
    try:
        s = {**DEFAULTS, **spec}
        if s["kind"] == "train":
            r = train(s)
            out = dict(val_loss=r["val_loss"], train_loss=r["train_loss"], diverged=r["diverged"], hist=r["hist"], n_params=r["n_params"])
        elif s["kind"] == "lazy":
            r = train(s, keep_model=True)
            recs = []
            if not r["diverged"]:
                x, _ = common.get_batch(s["data"], "val", min(8, s["batch_size"]), s["block_size"], torch.Generator().manual_seed(5))
                recs = block_nonlinearity(r["model"], r["init_state"], x)
            out = dict(val_loss=r["val_loss"], diverged=r["diverged"], layers=recs)
        elif s["kind"] == "target":
            r = train(s, keep_model=True)
            recs, spectra = ([], {}) if r["diverged"] else delta_w_stats(r["model"], r["init_state"])
            out = dict(val_loss=r["val_loss"], train_loss=r["train_loss"], diverged=r["diverged"], hist=r["hist"],
                       n_params=r["n_params"], dw=recs, spectra=spectra)
        else:
            raise ValueError(s["kind"])
        out.update(seconds=time.time() - t0, device=common.DEVICE, error=None)
    except Exception as e:
        out = dict(error=f"{type(e).__name__}: {e}", trace=traceback.format_exc(), seconds=time.time() - t0, device=common.DEVICE)
    finally:
        if common.DEVICE.startswith("cuda"): torch.cuda.empty_cache()
    return out

def _init_worker(q, data_root, threads):
    common.DATA_ROOT = data_root
    common.set_device(q.get())
    torch.set_num_threads(threads)

def cost(spec):
    s = {**DEFAULTS, **spec}
    w, d = s["width"], s["depth"]
    v = common.load_data(s["data"])["vocab"]
    return s["steps"] * s["batch_size"] * s["block_size"] * (12 * w * w * d + 2 * w * v + 1e5 + 2e3 * d)

class Runner:
    def __init__(self, cache_path, devices, extra_caches=(), threads_per_worker=None):
        self.cache_path, self.devices = cache_path, list(devices)
        self.threads = threads_per_worker or max(1, (os.cpu_count() or 2) // max(1, len(self.devices)))
        self.cache, local, imported = {}, set(), {}
        if os.path.exists(cache_path):
            with open(cache_path) as f:
                for line in f:
                    try:
                        rec = json.loads(line)
                        if rec["result"].get("error") is None: self.cache[rec["key"]] = rec["result"]; local.add(rec["key"])
                    except Exception:
                        pass
        for path in extra_caches:
            with open(path) as f:
                for line in f:
                    try:
                        rec = json.loads(line)
                        if rec["result"].get("error") is None and rec["key"] not in self.cache:
                            self.cache[rec["key"]] = rec["result"]; imported[rec["key"]] = line.rstrip("\n")
                    except Exception:
                        pass
        # v5: copy every imported run into this session's cache file, so the next session only needs THIS output
        if imported:
            with open(cache_path, "a") as f:
                for k, line in imported.items():
                    if k not in local: f.write(line + "\n")
        print(f"Runner: {len(self.cache)} cached results loaded ({len(imported)} imported from {len(extra_caches)} input file(s)); devices = {self.devices}")

    def _store(self, key, spec, result):
        self.cache[key] = result
        with open(self.cache_path, "a") as f:
            f.write(json.dumps(dict(key=key, spec=spec, result=result), default=str) + "\n")

    def estimate(self, specs, bench_steps=8):
        """Times a few steps per distinct shape on device 0 and extrapolates. Returns estimated hours."""
        todo = [s for s in specs if spec_key(s) not in self.cache]
        if not todo: return 0.0
        shapes, sps = {}, {}
        for s in todo:
            k = (s["width"], s["depth"], s.get("opt", "muon"))
            shapes.setdefault(k, []).append(s)
        prev = common.DEVICE
        common.set_device(self.devices[0])
        for k, ss in shapes.items():
            b = dict(ss[0], steps=bench_steps, eval_iters=1, log_every=0, kind="train")
            train(dict(b, steps=2))                           # warm-up
            t0 = time.time(); train(b); sps[k] = (time.time() - t0) / bench_steps
        common.set_device(prev)
        total = sum(sps[k] * (s["steps"] + 2 * s["eval_iters"]) for k, ss in shapes.items() for s in ss)
        return total / 3600 / max(1, len(self.devices))

    def run(self, specs, label="jobs"):
        keys = [spec_key(s) for s in specs]
        todo, seen = [], set()
        for s, k in zip(specs, keys):
            if k not in self.cache and k not in seen:
                todo.append((k, s)); seen.add(k)
        print(f"[{label}] {len(specs)} jobs: {len(specs) - len(todo)} cached or duplicate, {len(todo)} to run on {len(self.devices)} worker(s)")
        todo.sort(key=lambda ks: -cost(ks[1]))
        t0, done, errors = time.time(), 0, 0
        every = max(1, len(todo) // 15)
        def report():
            el = time.time() - t0
            eta = el / done * (len(todo) - done) if done else float("nan")
            print(f"[{label}] {done}/{len(todo)}  elapsed {el/60:.1f} min  ETA {eta/60:.1f} min  errors {errors}", flush=True)
        if len(self.devices) <= 1:
            common.set_device(self.devices[0])
            for k, s in todo:
                r = run_job(s); done += 1
                if r.get("error"): errors += 1; print("  job error:", r["error"])
                else: self._store(k, s, r)
                if done % every == 0 or done == len(todo): report()
        elif todo:
            ctx = mp.get_context("spawn")
            mgr = ctx.Manager(); q = mgr.Queue()
            for d in self.devices: q.put(d)
            with ProcessPoolExecutor(max_workers=len(self.devices), mp_context=ctx, initializer=_init_worker,
                                     initargs=(q, os.path.abspath(common.DATA_ROOT), self.threads)) as ex:
                futs = {ex.submit(run_job, s): (k, s) for k, s in todo}
                for fut in as_completed(futs):
                    k, s = futs[fut]
                    r = fut.result(); done += 1
                    if r.get("error"): errors += 1; print("  job error:", r["error"])
                    else: self._store(k, s, r)
                    if done % every == 0 or done == len(todo): report()
            mgr.shutdown()
        if errors: print(f"[{label}] {errors} job(s) failed and were not cached; re-run this cell to retry them.")
        return [dict(spec=s, **self.cache.get(k, dict(val_loss=float('nan'), diverged=True, error="missing"))) for s, k in zip(specs, keys)]