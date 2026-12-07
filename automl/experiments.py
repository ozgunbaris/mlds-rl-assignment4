"""Experiments of the report.

    python -m automl.experiments grid      # f(B, activation) on 13 batch sizes x 3 activations x 3 seeds
    python -m automl.experiments ga        # genetic algorithm (seed 0 of the training runs)
    python -m automl.experiments bo        # Bayesian optimisation
    python -m automl.experiments final     # final models of both methods on training + validation data

Results go to results/<name>/. Every trained candidate is stored in results/<name>/cache.json, so an
interrupted experiment resumes without training a candidate twice.
"""
import argparse
import json
import math
import os
import re
import time
from dataclasses import asdict
from multiprocessing import get_context

import numpy as np

RES = "results"
GRID_B = [16, 23, 32, 45, 64, 91, 128, 181, 256, 362, 512, 724, 1024]
_SPLIT = None


def _split():
    global _SPLIT
    if _SPLIT is None:
        import torch
        torch.set_num_threads(1)
        from .data import build_split
        _SPLIT = build_split()
    return _SPLIT


def _job(args):
    B, act, seed, cfg_kw = args
    from .train import TrainConfig, fitness
    f, h = fitness(B, act, _split(), TrainConfig(seed=seed, **cfg_kw))
    return dict(B=B, activation=act, seed=seed, f=f, best_epoch=h["best_epoch"], best_step=h["best_step"],
                epochs=h["epoch"][-1], steps=h["steps"][-1], stop=h["stop_reason"], seconds=h["total_seconds"],
                curve_steps=h["steps"], curve_val=h["val_f1"])


class Cache:
    """Trained candidates on disk: key 'B|activation|seed' -> result of _job."""

    def __init__(self, path):
        self.path = path
        self.d = json.load(open(path)) if os.path.exists(path) else {}

    def key(self, B, a, s):
        from .train import check_hparams
        return f"{check_hparams(B, a)}|{a}|{int(s)}"   # rejects a non-integer or out-of-range B

    def missing(self, jobs):
        seen, out = set(), []
        for B, a, s in jobs:
            k = self.key(B, a, s)
            if k not in self.d and k not in seen:
                seen.add(k); out.append((B, a, s))
        return out

    def run(self, jobs, workers, cfg_kw=None):
        todo = self.missing(jobs)
        if todo:
            with get_context("spawn").Pool(min(workers, len(todo))) as pool:
                for r in pool.imap_unordered(_job, [(B, a, s, cfg_kw or {}) for B, a, s in todo]):
                    self.d[self.key(r["B"], r["activation"], r["seed"])] = r
                    self.save()
                    print(f"  trained B={r['B']:4d} {r['activation']:7s} seed {r['seed']}: F1 {r['f']:.4f} "
                          f"({r['stop']}, {r['steps']} steps, {r['seconds']:.0f} s)", flush=True)
        return [self.d[self.key(B, a, s)] for B, a, s in jobs]

    def save(self):
        tmp = self.path + ".tmp"
        json.dump(self.d, open(tmp, "w"))
        os.replace(tmp, self.path)


def grid(workers, seeds=(0, 1, 2)):
    from .train import ACTIVATIONS
    out = os.path.join(RES, "grid"); os.makedirs(out, exist_ok=True)
    c = Cache(os.path.join(out, "cache.json"))
    jobs = [(B, a, s) for s in seeds for a in ACTIVATIONS for B in GRID_B]
    c.run(jobs, workers)
    rows = [{k: v for k, v in r.items() if not k.startswith("curve")} for r in c.run(jobs, workers)]
    import pandas as pd
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, "grid.csv"), index=False)
    print(df.pivot_table(index="B", columns="activation", values="f", aggfunc="mean").round(4))


def ga(workers, seed=0, train_seed=0, tag="ga", **kw):
    from .ga import GAConfig, run_ga
    out = os.path.join(RES, tag); os.makedirs(out, exist_ok=True)
    c = Cache(os.path.join(out, "cache.json"))
    cfg = GAConfig(seed=seed, **kw)

    def f(B, a):
        return c.run([(B, a, train_seed)], 1)[0]["f"]

    def f_batch(cands):
        c.run([(B, a, train_seed) for B, a in cands], workers)

    t0 = time.time()
    log = run_ga(f, cfg, f_batch=f_batch)
    log["seconds"] = time.time() - t0
    log["trainings"] = len(c.d)
    json.dump(log, open(os.path.join(out, "ga_log.json"), "w"), indent=1, default=float)
    print("GA result", log["result"], "best ever", log["best_ever"], f"{len(c.d)} trainings, {log['seconds']:.0f} s")
    return log


def bo(seed=0, train_seed=0, init_points=5, n_iter=25, tag="bo", alpha=1e-6):
    from .bo import run_bo, posterior
    out = os.path.join(RES, tag); os.makedirs(out, exist_ok=True)
    c = Cache(os.path.join(out, "cache.json"))

    def f(B, a):
        return c.run([(B, a, train_seed)], 1)[0]["f"]

    t0 = time.time()
    log, text, opt = run_bo(f, init_points=init_points, n_iter=n_iter, seed=seed, alpha=alpha)
    text = re.sub(r"\x1b\[[0-9;]*m", "", text)
    log["seconds"] = time.time() - t0
    log["trainings"] = len(c.d)
    post = posterior(opt)
    log["posterior"] = {a: dict(log2B=v[0].tolist(), mean=v[1].tolist(), sd=v[2].tolist()) for a, v in post.items()}
    json.dump(log, open(os.path.join(out, "bo_log.json"), "w"), indent=1)
    open(os.path.join(out, "progress.txt"), "w").write(text)
    print(text)
    print("BO result", log["result"], f"{len(c.d)} trainings, {log['seconds']:.0f} s")
    return log


def _final_job(args):
    B, act, seed, epochs = args
    import torch
    from .train import TrainConfig, macro_f1, train
    s = _split()
    x, y = s.train_val()
    model, h = train(B, act, x, y, TrainConfig(seed=seed), epochs=epochs)
    with torch.no_grad():
        pred = model(s.x_te).argmax(1)
    return dict(B=B, activation=act, seed=seed, epochs=epochs, test_f1=macro_f1(s.y_te, pred),
                test_acc=float((pred == s.y_te).double().mean()), train_f1=h["train_f1"], train_loss=h["train_loss"],
                epoch=h["epoch"], steps=h["steps"], seconds=h["total_seconds"],
                pred=pred.tolist())


def final(workers, seeds=(0, 1, 2, 3, 4)):
    """Train each method's chosen (B, activation) on all training + validation images for the number of
    epochs at which its tuning run reached its best validation F1, then score the test set once."""
    out = os.path.join(RES, "final"); os.makedirs(out, exist_ok=True)
    chosen = {}
    for m, path, key in [("ga", "ga/ga_log.json", "result"), ("bo", "bo/bo_log.json", "result")]:
        r = json.load(open(os.path.join(RES, path)))[key]
        cache = Cache(os.path.join(RES, m, "cache.json"))
        tune = cache.d[cache.key(r["B"], r["activation"], 0)]
        chosen[m] = dict(B=r["B"], activation=r["activation"], val_f1=tune["f"], epochs=max(1, tune["best_epoch"]),
                         best_step=tune["best_step"])
    jobs = []
    for m, c in chosen.items():
        for s in seeds:
            jobs.append((c["B"], c["activation"], s, c["epochs"]))
    jobs = list(dict.fromkeys(jobs))
    res = {}
    with get_context("spawn").Pool(min(workers, len(jobs))) as pool:
        for r in pool.imap_unordered(_final_job, jobs):
            res[(r["B"], r["activation"], r["seed"])] = r
            print(f"  final B={r['B']} {r['activation']} seed {r['seed']}: test F1 {r['test_f1']:.4f} ({r['seconds']:.0f} s)", flush=True)
    summary = {}
    for m, c in chosen.items():
        runs = [res[(c["B"], c["activation"], s)] for s in seeds]
        summary[m] = dict(c, test_f1=[r["test_f1"] for r in runs], test_acc=[r["test_acc"] for r in runs],
                          test_f1_mean=float(np.mean([r["test_f1"] for r in runs])),
                          test_f1_seed0=runs[0]["test_f1"], runs=runs)
        print(m, c, "test F1 seed 0", round(runs[0]["test_f1"], 4), "mean of", len(seeds), round(summary[m]["test_f1_mean"], 4))
    json.dump(summary, open(os.path.join(out, "final.json"), "w"))
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("what", choices=["grid", "ga", "bo", "final"])
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    if a.what == "grid":
        grid(a.workers)
    elif a.what == "ga":
        ga(a.workers, seed=a.seed)
    elif a.what == "bo":
        bo(seed=a.seed)
    else:
        final(a.workers)


if __name__ == "__main__":
    main()
