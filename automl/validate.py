"""Validation experiments. Each one states a prediction and measures it.

    python -m automl.validate                 # all sections
    python -m automl.validate --only grid_values search_sim
    python -m automl.validate --list

Results: results/validation/<id>.md and <id>.json; results/validation/validation.md joins them.
The sections read results/grid (python -m automl.experiments grid) and, where stated, the GA, BO and
final runs.
"""
import argparse
import json
import math
import os
import time
from multiprocessing import get_context

import numpy as np
import pandas as pd

from .train import ACTIVATIONS, B_MAX, B_MIN

RES = "results"
OUT = os.path.join(RES, "validation")


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out) + "\n"


def save(name, title, md, numbers):
    os.makedirs(OUT, exist_ok=True)
    open(os.path.join(OUT, name + ".md"), "w").write(f"## {title}\n\n{md}\n")
    json.dump(numbers, open(os.path.join(OUT, name + ".json"), "w"), indent=1, default=float)
    print(f"[{name}] done", flush=True)


def load_grid():
    return pd.read_csv(os.path.join(RES, "grid", "grid.csv"))


# ------------------------------------------------------------------ f on the grid and its noise
def grid_values():
    """L1. The values of f on the grid, the noise of f, and the set of candidates tied with the best."""
    g = load_grid()
    m = g.groupby(["activation", "B"])["f"].agg(["mean", "std", "count"]).reset_index()
    noise = float(np.sqrt((m["std"] ** 2).mean()))           # pooled std over the 39 grid points
    best = m.loc[m["mean"].idxmax()]
    se_diff = noise * math.sqrt(2 / int(m["count"].min()))
    m["tied"] = m["mean"] >= best["mean"] - 2 * se_diff
    s0 = g[g.seed == 0].set_index(["activation", "B"])["f"]
    rows = []
    for a in ACTIVATIONS:
        mm = m[m.activation == a]
        rows.append([a, f"{mm['mean'].max():.4f}", int(mm.loc[mm['mean'].idxmax(), 'B']), f"{mm['mean'].min():.4f}",
                     int(mm.loc[mm['mean'].idxmin(), 'B']), f"{mm['std'].mean():.4f}", int(mm["tied"].sum())])
    stop = g["stop"].value_counts().to_dict()
    rank0 = s0.rank(ascending=False)
    num = dict(noise_sd=noise, best=dict(activation=best["activation"], B=int(best["B"]), mean=float(best["mean"])),
               tied=[dict(activation=r.activation, B=int(r.B), mean=float(r["mean"])) for _, r in m[m.tied].iterrows()],
               two_se_of_difference=2 * se_diff, stop_reasons=stop, n_runs=int(len(g)),
               seed0_best=dict(zip(["activation", "B"], [str(x) for x in s0.idxmax()]), f=float(s0.max())),
               seconds_total=float(g["seconds"].sum()), steps_median=float(g["steps"].median()),
               spearman_seed0_vs_mean=float(pd.Series(s0.values).corr(pd.Series(m.set_index(['activation', 'B']).loc[s0.index]['mean'].values), method="spearman")))
    md = ("13 batch sizes (log-spaced, 16 to 1024) x 3 activations x 3 training seeds, each trained to convergence. "
          f"Prediction: f varies with B and the activation by more than its seed-to-seed noise. The pooled standard deviation "
          f"over seeds is {noise:.4f}; two grid means differ significantly when their gap exceeds {2 * se_diff:.4f} "
          "(two standard errors of a difference of two 3-seed means).\n\n"
          + table(["activation", "best mean F1", "at B", "worst mean F1", "at B", "mean std over seeds", "points tied with the overall best"], rows)
          + f"\nOverall best grid mean: {best['activation']}, B = {int(best['B'])}, {best['mean']:.4f}. Tied set ({int(m.tied.sum())} of 39): "
          + ", ".join(f"{r.activation} {int(r.B)}" for _, r in m[m.tied].iterrows())
          + f". Stop reasons: {stop}. Seed 0 alone ranks the 39 points with Spearman correlation {num['spearman_seed0_vs_mean']:.2f} to the 3-seed means.\n")
    save("grid_values", "L1. f(B, activation) on the reference grid, and its noise", md, num)


# ------------------------------------------------------------------ surrogate for repeated runs
class Surrogate:
    """f(B, a) for simulations: the 3-seed grid mean of activation a, linearly interpolated in log2 B,
    plus Gaussian noise with the measured seed-to-seed standard deviation. A candidate keeps one noise
    draw for the whole run, as the cached seed-0 evaluation does in the real runs."""

    def __init__(self, grid, noise_sd, rng):
        m = grid.groupby(["activation", "B"])["f"].mean()
        self.xs = {a: np.log2(m[a].index.values.astype(float)) for a in ACTIVATIONS}
        self.ys = {a: m[a].values for a in ACTIVATIONS}
        self.noise, self.rng, self.memo, self.n = noise_sd, rng, {}, 0

    def true(self, B, a):
        return float(np.interp(math.log2(B), self.xs[a], self.ys[a]))

    def __call__(self, B, a):
        k = (int(B), a)
        if k not in self.memo:
            self.n += 1
            self.memo[k] = self.true(B, a) + self.noise * self.rng.standard_normal()
        return self.memo[k]

    def best_true(self):
        Bs = np.arange(B_MIN, B_MAX + 1)
        return max((self.true(B, a), B, a) for a in ACTIVATIONS for B in Bs)


def _sim_job(args):
    method, rep, budget, kw, noise_scale = args
    from .bo import run_bo
    from .ga import GAConfig, run_ga
    grid = load_grid()
    noise = json.load(open(os.path.join(OUT, "grid_values.json")))["noise_sd"] * noise_scale
    rng = np.random.default_rng([rep, 991])
    s = Surrogate(grid, noise, rng)
    if method == "ga":
        log = run_ga(s, GAConfig(seed=rep, **kw))
        pick, ever = log["result"], log["best_ever"]
        out = dict(B=pick["B"], a=pick["activation"], everB=ever["B"], evera=ever["activation"])
    elif method == "bo":
        log, _, _ = run_bo(s, init_points=kw.get("init_points", 5), n_iter=budget - kw.get("init_points", 5), seed=rep,
                           alpha=kw.get("alpha", 1e-6), verbose=0)
        out = dict(B=log["result"]["B"], a=log["result"]["activation"])
    else:                                  # random search: uniform in log2 B and in the activation
        best = (-1, None, None)
        for _ in range(budget):
            B = int(round(2 ** rng.uniform(4, 10))); a = ACTIVATIONS[rng.integers(3)]
            best = max(best, (s(B, a), B, a))
        out = dict(B=best[1], a=best[2])
    top, _, _ = s.best_true()
    out.update(method=method, rep=rep, evals=s.n, regret=top - s.true(out["B"], out["a"]))
    if "everB" in out:
        out["regret_ever"] = top - s.true(out["everB"], out["evera"])
    return out


def _simulate(jobs, workers=8):
    with get_context("spawn").Pool(workers) as pool:
        return list(pool.imap_unordered(_sim_job, jobs))


def search_sim(reps=100, workers=8):
    """G4, B1. GA, BO and random search on the surrogate, 100 repetitions each, compared by regret."""
    lt = json.load(open(os.path.join(OUT, "grid_values.json")))
    ga_budget = None
    variants = [("ga", "ga window", dict(scaling="window")), ("ga", "ga raw", dict(scaling="raw")),
                ("ga", "ga window, no mutation", dict(scaling="window", pm=0.0)),
                ("bo", "bo alpha 1e-6", dict(alpha=1e-6)), ("bo", "bo alpha = noise", dict(alpha="noise"))]
    rows, num = [], {}
    t0 = time.time()
    res_all = {}
    for method, label, kw in variants:
        kw = dict(kw)
        if kw.get("alpha") == "noise":
            g = load_grid()
            kw["alpha"] = float(lt["noise_sd"] ** 2 / g.groupby(["activation", "B"])["f"].mean().var())
        budget = 30
        res = _simulate([(method, r, budget, kw, 1.0) for r in range(reps)], workers)
        res_all[label] = res
    ga_evals = int(np.median([r["evals"] for r in res_all["ga window"]]))
    for budget in [30, ga_evals]:
        res_all[f"random {budget}"] = _simulate([("random", r, budget, {}, 1.0) for r in range(reps)], workers)
    thr = lt["two_se_of_difference"]
    for label, res in res_all.items():
        reg = np.array([r["regret"] for r in res])
        ev = np.array([r["evals"] for r in res])
        d = dict(regret_mean=float(reg.mean()), regret_median=float(np.median(reg)), regret_p90=float(np.quantile(reg, 0.9)),
                 within_noise=float((reg <= thr).mean()), evals_median=float(np.median(ev)),
                 activation_share={a: float(np.mean([r["a"] == a for r in res])) for a in ACTIVATIONS})
        if "regret_ever" in res[0]:
            d["regret_ever_mean"] = float(np.mean([r["regret_ever"] for r in res]))
        num[label] = d
        rows.append([label, f"{d['evals_median']:.0f}", f"{d['regret_mean']:.4f}", f"{d['regret_p90']:.4f}",
                     f"{100 * d['within_noise']:.0f}%", f"{d.get('regret_ever_mean', float('nan')):.4f}",
                     ", ".join(f"{a} {100 * v:.0f}%" for a, v in d["activation_share"].items())])
    num["seconds"] = time.time() - t0
    num["threshold"] = thr
    md = ("The surrogate is the 3-seed grid mean interpolated in log2 B plus noise with the measured standard deviation "
          f"({lt['noise_sd']:.4f}). Regret = true value of the best possible candidate minus the true value of the returned one. "
          f"'Within noise' counts runs whose regret is at most {thr:.4f} (two standard errors). Each method ran {reps} times. "
          "Prediction: GA and BO beat random search with the same number of trainings; windowed roulette beats raw roulette, "
          "because raw fitness values of 0.94 to 0.96 give every individual almost the same selection probability.\n\n"
          + table(["method", "trainings (median)", "mean regret", "90th percentile regret", "within noise",
                   "mean regret of best ever (GA)", "activation returned"], rows))
    # the same comparison with one fifth of the noise: differences between candidates now exceed the noise
    rows2, low = [], {}
    for method, label, kw, budget in [("ga", "ga window", dict(scaling="window"), 30), ("ga", "ga raw", dict(scaling="raw"), 30),
                                      ("bo", "bo alpha 1e-6", dict(alpha=1e-6), 30), ("random", "random 30", {}, 30),
                                      ("random", f"random {ga_evals}", {}, ga_evals)]:
        res = _simulate([(method, r, budget, kw, 0.2) for r in range(reps)], workers)
        reg = np.array([r["regret"] for r in res])
        low[label] = dict(regret_mean=float(reg.mean()), within_0001=float((reg <= 0.001).mean()),
                          evals_median=float(np.median([r["evals"] for r in res])))
        rows2.append([label, f"{low[label]['evals_median']:.0f}", f"{reg.mean():.4f}", f"{100 * (reg <= 0.001).mean():.0f}%"])
    num["noise_one_fifth"] = low
    md += ("\nThe same comparison with noise of standard deviation 0.0005 (one fifth). Prediction: when the differences "
           "between candidates exceed the noise, GA and BO beat random search.\n\n"
           + table(["method", "trainings (median)", "mean regret", "regret at most 0.001"], rows2))
    save("search_sim", "G4, B1. Repeated GA, BO and random-search runs on a surrogate of f", md, num)


# ------------------------------------------------------------------ GA operators on real numbers
def ga_operators():
    """G1, G2, G3. Roulette frequencies, selection pressure, operator counts and ages in the real GA run."""
    from .ga import roulette, selection_weights
    log = json.load(open(os.path.join(RES, "ga", "ga_log.json")))
    fit = np.array([m["fitness"] for m in log["generations"][0]["members"]])
    rng = np.random.default_rng(0)
    n = 200000
    num, rows = {}, []
    from scipy import stats
    reps = 50
    for sc in ["raw", "window"]:
        p = selection_weights(fit, sc)
        pv, dev = [], []
        for _ in range(reps):
            cnt = np.bincount(roulette(p, rng, n), minlength=len(p))
            pv.append(stats.chisquare(cnt, p * n).pvalue); dev.append(np.abs(cnt / n - p).max())
        pv = np.array(pv)
        num[sc] = dict(p=p.tolist(), ratio=float(p.max() / p.min()), chi2_p_median=float(np.median(pv)),
                       share_p_below_005=float((pv < 0.05).mean()), ks_uniform_p=float(stats.kstest(pv, "uniform").pvalue),
                       max_abs_dev=float(np.max(dev)))
        rows.append([sc, f"{p.min():.4f} to {p.max():.4f}", f"{p.max() / p.min():.2f}", f"{np.median(pv):.2f}",
                     f"{100 * (pv < 0.05).mean():.0f}%", f"{num[sc]['max_abs_dev']:.4f}"])
    cfg = log["config"]
    gens = log["generations"]
    n_child = cfg["n_offspring"] * cfg["generations"]
    lifespan = cfg["pop_size"] // cfg["n_offspring"]
    ages = [m["age"] for g in gens for m in g["members"]]
    life = {}
    for g in gens:
        for m in g["members"]:
            life.setdefault(m["uid"], []).append(g["generation"])
    first = {m["uid"] for m in gens[0]["members"]}
    complete = [len(v) for u, v in life.items() if u not in first and v[0] + lifespan - 1 <= gens[-1]["generation"]]
    initial = sorted(len(v) for u, v in life.items() if u in first)
    best_lost = sum(1 for i in range(1, len(gens)) if gens[i]["max"] < gens[i - 1]["max"] - 1e-12)
    num.update(children=n_child, crossovers=log["crossovers"], copies=log["copies"], flips=log["flips"],
               expected_flips=n_child * 12 * cfg["pm"], repairs=log["repairs"], max_age=max(ages), lifespan=lifespan,
               lifetimes=sorted(set(complete)), initial_lifetimes=initial, generations_where_best_fell=best_lost,
               result=log["result"], best_ever=log["best_ever"], trainings=log["trainings"])
    md = (f"Roulette: {reps} repetitions of {n:,} spins on the generation-0 fitness of the real run. Prediction: observed "
          "frequencies match the selection probabilities, so the chi-square p-values are uniform and about 5% fall below 0.05.\n\n"
          + table(["scaling", "selection probability range", "best / worst", "median chi-square p", "p below 0.05",
                   "largest frequency error"], rows)
          + f"\nOperators over {n_child} children: {log['crossovers']} crossovers and {log['copies']} copies (expected share 0.9), "
            f"{log['flips']} bit flips (expected {n_child * 12 * cfg['pm']:.0f}), {log['repairs']} repairs of the invalid activation code. "
            f"Age-based replacement: largest age {max(ages)} (lifespan {lifespan} generations). Every child whose life ended "
            f"within the run lived {sorted(set(complete))} generations. The 12 initial individuals share age 0, so the first "
            f"three replacements removed them by fitness, 4 at a time (lifetimes {initial}); the best fitness of the population fell in {best_lost} of "
            f"{len(gens) - 1} generations because the best individual reached its age limit. "
            f"Best of the last generation: {log['result']}; best ever: {log['best_ever']}.\n")
    save("ga_operators", "G1-G3. Roulette, operators and age-based replacement in the real GA run", md, num)


def known_optimum(reps=30):
    """G5, B2. A noise-free function with a known maximum: both methods must find it."""
    def f(B, a):
        return {"relu": 0.95, "sigmoid": 0.93, "tanh": 0.96}[a] - 0.004 * (math.log2(B) - math.log2(181)) ** 2
    from .bo import run_bo
    from .ga import GAConfig, run_ga
    out = {"ga": [], "bo": []}
    for r in range(reps):
        lg = run_ga(f, GAConfig(seed=r)); out["ga"].append(lg["best_ever"])
        lb, _, _ = run_bo(f, init_points=5, n_iter=25, seed=r, verbose=0); out["bo"].append(lb["result"])
    num, rows = {}, []
    for m, res in out.items():
        act_ok = np.mean([x["activation"] == "tanh" for x in res])
        lb = np.array([math.log2(x["B"]) for x in res])
        Bs = [x["B"] for x in res]
        d = dict(activation_correct=float(act_ok), log2B_abs_err_median=float(np.median(np.abs(lb - math.log2(181)))),
                 within_factor_1_2=float(np.mean(np.abs(lb - math.log2(181)) <= math.log2(1.2))),
                 exact_181=float(np.mean([b == 181 for b in Bs])), B_min=int(min(Bs)), B_max=int(max(Bs)), B_all=Bs)
        num[m] = d
        rows.append([m.upper(), f"{100 * act_ok:.0f}%", f"{d['log2B_abs_err_median']:.3f}", f"{100 * d['within_factor_1_2']:.0f}%",
                     f"{100 * d['exact_181']:.0f}%", f"{d['B_min']} to {d['B_max']}"])
    md = ("f(B, a) = c_a - 0.004 (log2 B - log2 181)^2 with c = 0.95, 0.93, 0.96 for relu, sigmoid, tanh: maximum at tanh, "
          f"B = 181, no noise, {reps} runs per method (GA: 12 x 15 generations, best ever; BO: 5 + 25 probes). Prediction: "
          "both return tanh and a batch size near 181.\n\n"
          + table(["method", "returns tanh", "median absolute error of log2 B", "B within a factor 1.2 of 181", "B = 181 exactly",
                   "range of returned B"], rows))
    save("known_optimum", "G5, B2. A noise-free function with a known maximum", md, num)


def convergence_rule():
    """L2. Patience counted in epochs stops large batches early; counted in steps it does not."""
    import torch
    torch.set_num_threads(4)
    from .data import build_split
    from .train import TrainConfig, fitness
    s = build_split()
    n = len(s.y_tr)
    rows, num = [], {}
    for a in ["relu", "tanh"]:
        for B in [16, 128, 1024]:
            spe = math.ceil(n / B)
            f_ep, h_ep = fitness(B, a, s, TrainConfig(patience_steps=15 * spe, min_patience_epochs=15, eval_every_steps=1))
            f_st = load_grid().query("activation == @a and B == @B and seed == 0")["f"].iloc[0]
            num[f"{a}_{B}"] = dict(epoch_patience=f_ep, step_patience=float(f_st), steps_epoch_rule=h_ep["steps"][-1])
            rows.append([a, B, spe, f"{f_ep:.4f} ({h_ep['steps'][-1]} steps)", f"{f_st:.4f}"])
    md = ("The same seed-0 run stopped by two rules: no validation gain for 15 epochs, or for 3,000 SGD steps (the rule used). "
          "Prediction: the epoch rule stops B = 1024 (8 steps per epoch) after a few hundred steps and lowers its F1, while B = 16 "
          "(476 steps per epoch) is unaffected.\n\n"
          + table(["activation", "B", "steps per epoch", "F1, patience 15 epochs", "F1, patience 3,000 steps"], rows))
    save("convergence_rule", "L2. Convergence rule and the bias against large batches", md, num)


def lr_sensitivity():
    """L3. Whether the best B depends on the fixed learning rate."""
    from .experiments import Cache
    out = os.path.join(RES, "lr_check"); os.makedirs(out, exist_ok=True)
    rows, num = [], {}
    for lr in [0.03, 0.3]:
        c = Cache(os.path.join(out, f"cache_lr{lr}.json"))
        jobs = [(B, a, 0) for a in ["relu", "tanh"] for B in [16, 64, 256, 1024]]
        res = c.run(jobs, 8, dict(lr=lr))
        for r in res:
            num[f"lr{lr}_{r['activation']}_{r['B']}"] = r["f"]
    g = load_grid().query("seed == 0")
    for a in ["relu", "tanh"]:
        for B in [16, 64, 256, 1024]:
            base = float(g.query("activation == @a and B == @B")["f"].iloc[0])
            num[f"lr0.1_{a}_{B}"] = base
            rows.append([a, B, f"{num[f'lr0.03_{a}_{B}']:.4f}", f"{base:.4f}", f"{num[f'lr0.3_{a}_{B}']:.4f}"])
    md = ("Seed-0 fitness at three learning rates. Prediction: a larger learning rate helps large batches more than small "
          "ones, because the step count per epoch falls with B.\n\n"
          + table(["activation", "B", "lr 0.03", "lr 0.1 (used)", "lr 0.3"], rows))
    gain = {a: {B: num[f"lr0.3_{a}_{B}"] - num[f"lr0.03_{a}_{B}"] for B in [16, 64, 256, 1024]} for a in ["relu", "tanh"]}
    best = {lr: {a: max([16, 64, 256, 1024], key=lambda B: num[f"lr{lr}_{a}_{B}"]) for a in ["relu", "tanh"]} for lr in [0.03, 0.1, 0.3]}
    num.update(gain_lr03_minus_lr003=gain, best_B=best)
    md += ("\nGain from lr 0.03 to lr 0.3: " + "; ".join(f"{a}: " + ", ".join(f"B = {B} {v:+.4f}" for B, v in g.items()) for a, g in gain.items())
           + ". Best of the four batch sizes at lr 0.03 / 0.1 / 0.3: "
           + "; ".join(f"{a}: " + " / ".join(str(best[lr][a]) for lr in [0.03, 0.1, 0.3]) for a in ["relu", "tanh"]) + ".\n")
    save("lr_sensitivity", "L3. Sensitivity of f to the fixed learning rate", md, num)


def data_checks():
    """L4. Test-set isolation, duplicates and macro versus micro F1."""
    import hashlib
    from .data import load_digits, stratified_split
    x, y, xt, yt, w = load_digits()
    tr, va = stratified_split(y)
    h = lambda a: hashlib.md5(a.tobytes()).hexdigest()
    htr = {h(a) for a in x}
    dup_test = int(sum(h(a) in htr for a in xt))
    hva = [h(a) for a in x[va]]; htr_split = {h(a) for a in x[tr]}
    dup_val = int(sum(k in htr_split for k in hva))
    counts = np.bincount(y, minlength=10); tcounts = np.bincount(yt, minlength=10)
    num = dict(n_train=int(len(tr)), n_val=int(len(va)), n_test=int(len(yt)), train_class_counts=counts.tolist(),
               test_class_counts=tcounts.tolist(), test_images_also_in_train=dup_test, val_images_also_in_train_split=dup_val,
               writers=int(len(np.unique(w))), max_class_share=float(counts.max() / counts.sum()),
               min_class_share=float(counts.min() / counts.sum()))
    fin = os.path.join(RES, "final", "final.json")
    if os.path.exists(fin):
        from .train import macro_f1
        import torch
        fj = json.load(open(fin))
        for m in fj:
            pred = np.array(fj[m]["runs"][0]["pred"])
            micro = float((pred == yt).mean())
            keep = np.array([h(a) not in htr for a in xt])
            num[m] = dict(macro=macro_f1(yt, pred), micro=micro, macro_without_dups=macro_f1(yt[keep], pred[keep]),
                          per_class_f1=[float(v) for v in _per_class(yt, pred)])
    md = (f"{len(tr)} training, {len(va)} validation and {len(yt)} test images (digits of 100 writers). Class shares in the "
          f"training data range from {100 * num['min_class_share']:.1f}% to {100 * num['max_class_share']:.1f}%. "
          f"{dup_test} test images are pixel-identical to a training image and {dup_val} validation images to an image in the "
          "80% training split. The test images are loaded once and used only after tuning, by automl.experiments final.\n")
    for m in ["ga", "bo"]:
        if m in num:
            md += (f"\n{m.upper()} final model (seed 0): macro F1 {num[m]['macro']:.4f}, accuracy (micro F1) {num[m]['micro']:.4f}, "
                   f"macro F1 without the duplicated test images {num[m]['macro_without_dups']:.4f}; lowest class F1 "
                   f"{min(num[m]['per_class_f1']):.3f} (digit {int(np.argmin(num[m]['per_class_f1']))}).\n")
    save("data_checks", "L4. Data split, duplicates and the metric", md, num)


def _per_class(y, p):
    out = []
    for c in range(10):
        tp = np.sum((p == c) & (y == c)); fp = np.sum((p == c) & (y != c)); fn = np.sum((p != c) & (y == c))
        out.append(2 * tp / max(2 * tp + fp + fn, 1))
    return out


def final_check():
    """L5. Final models: seed spread of the test F1 and agreement with the validation F1."""
    fj = json.load(open(os.path.join(RES, "final", "final.json")))
    rows, num = [], {}
    for m, d in fj.items():
        t = np.array(d["test_f1"])
        tf = [r["train_f1"][-1] for r in d["runs"]]
        num[m] = dict(B=d["B"], activation=d["activation"], epochs=d["epochs"], val_f1=d["val_f1"], test_mean=float(t.mean()),
                      test_std=float(t.std(ddof=1)), test_seed0=float(t[0]), train_f1_final_mean=float(np.mean(tf)))
        rows.append([m.upper(), d["B"], d["activation"], d["epochs"], f"{d['val_f1']:.4f}", f"{t[0]:.4f}",
                     f"{t.mean():.4f} ({t.std(ddof=1):.4f})", f"{np.mean(tf):.4f}"])
    md = ("Each final model is trained on all 9,517 training and validation images for the number of epochs at which its "
          "tuning run reached its best validation F1, with 5 seeds. Prediction: test F1 is not below the validation F1 of "
          "the tuning run by more than the seed spread, because the test data was never used for any choice.\n\n"
          + table(["method", "B", "activation", "epochs", "validation F1 (tuning)", "test F1, seed 0", "test F1, 5 seeds (std)",
                   "final training F1"], rows))
    import torch
    torch.set_num_threads(4)
    from .data import build_split
    from .train import TrainConfig, macro_f1, train
    sp = build_split()
    for m, d in fj.items():
        model, h = train(d["B"], d["activation"], sp.x_tr, sp.y_tr, TrainConfig(seed=0), sp.x_va, sp.y_va, record_train=False)
        with torch.no_grad():
            num[m]["test_f1_tuning_model"] = macro_f1(sp.y_te, model(sp.x_te).argmax(1))
        num[m]["val_f1_tuning_model"] = h["best_val_f1"]
    md += ("\nThe tuning model of each method (80% training split, weights of the best validation epoch, seed 0) scores "
           + ", ".join(f"{m.upper()} {num[m]['test_f1_tuning_model']:.4f}" for m in fj)
           + " on the test data, against " + ", ".join(f"{num[m]['val_f1_tuning_model']:.4f}" for m in fj)
           + " on the validation data. Part of the gap between test and validation F1 is therefore present without the "
             "extra training images, and the rest comes with them.\n")
    save("final_check", "L5. Final models on the test data", md, num)


def plateau():
    """L6. With the same initial weights, converged models of different B make the same predictions."""
    import torch
    torch.set_num_threads(4)
    from .data import build_split
    from .train import TrainConfig, train
    g = load_grid()
    rows, num = [], {}
    for a in ACTIVATIONS:
        for sd in [0, 1, 2]:
            v = g.query("activation == @a and seed == @sd")["f"].round(10)
            num[f"{a}_seed{sd}_distinct"] = int(v.nunique())
        rows.append([a, " / ".join(str(num[f"{a}_seed{sd}_distinct"]) for sd in [0, 1, 2])])
    s = build_split()
    preds, info = {}, {}
    for a, B, sd in [("tanh", 16, 0), ("tanh", 128, 0), ("tanh", 512, 0), ("tanh", 1024, 0), ("tanh", 512, 1)]:
        m, h = train(B, a, s.x_tr, s.y_tr, TrainConfig(seed=sd), s.x_va, s.y_va, record_train=False)
        with torch.no_grad():
            preds[(B, sd)] = m(s.x_va).argmax(1)
        info[f"{B}_seed{sd}"] = dict(f=h["best_val_f1"], errors=int((preds[(B, sd)] != s.y_va).sum()), best_step=h["best_step"])
    keys = list(preds)
    agree = {f"B{k1[0]}s{k1[1]}_vs_B{k2[0]}s{k2[1]}": int((preds[k1] != preds[k2]).sum()) for i, k1 in enumerate(keys) for k2 in keys[i + 1:]}
    num.update(runs=info, disagreements=agree)
    md = ("Several seed-0 runs return exactly the same validation F1 (for example 0.958338 for tanh at B = 99, 484, 723 and 1024 "
          "in the BO run). Prediction: a converged run depends on its initial weights (fixed by the seed) far more than on B, so "
          "runs that share the seed end at the same predictions.\n\n"
          + table(["activation", "distinct F1 values among the 13 grid batch sizes, seeds 0 / 1 / 2"], rows)
          + "\nRetrained tanh runs (validation errors of 1,903): "
          + ", ".join(f"B = {k.split('_')[0]} seed {k.split('seed')[1]}: {v['errors']}" for k, v in info.items())
          + ". Validation images classified differently by two runs: "
          + ", ".join(f"{k}: {v}" for k, v in agree.items()) + ".\n")
    save("plateau", "L6. Identical results of converged runs that share the initial weights", md, num)


def run_audit():
    """L7. Every training of the report stopped by the convergence rule, and how many proposals the caches saved."""
    import glob
    from .train import TrainConfig
    cfg = TrainConfig()
    rows, num = [], {}
    for path in sorted(glob.glob(os.path.join(RES, "*", "cache*.json"))):
        if "first_run" in path:
            continue
        d = json.load(open(path))
        stops = pd.Series([v["stop"] for v in d.values()]).value_counts().to_dict()
        steps = [v["steps"] for v in d.values()]
        name = os.path.relpath(path, RES)
        num[name] = dict(trainings=len(d), stops=stops, max_steps=int(max(steps)), median_steps=float(np.median(steps)))
        rows.append([name, len(d), ", ".join(f"{k} {v}" for k, v in stops.items()), int(np.median(steps)), int(max(steps))])
    ga = json.load(open(os.path.join(RES, "ga", "ga_log.json")))
    proposals = len(ga["individuals"])
    last = ga["generations"][-1]["members"]
    top = max(m["fitness"] for m in last)
    ties = [m for m in last if m["fitness"] == top]
    num.update(step_limit=cfg.max_steps, patience_steps=cfg.patience_steps, ga_proposals=proposals,
               ga_trainings=ga["trainings"], ga_last_generation_ties=len(ties))
    md = (f"Prediction: every run stops because its validation F1 stopped rising for {cfg.patience_steps:,} steps, never at the "
          f"safety limit of {cfg.max_steps:,} steps, so every value is 'the validation F1 at convergence'.\n\n"
          + table(["cache", "trainings", "stop reasons", "median steps", "largest steps"], rows)
          + f"\nThe GA proposed {proposals} individuals and trained {ga['trainings']}; the others were already in its cache. "
            f"In the last generation {len(ties)} individual(s) share the highest fitness; on a tie the GA reports the first in "
            "population order.\n")
    save("run_audit", "L7. Stop reasons of every training and use of the cache", md, num)


SECTIONS = dict(grid_values=grid_values, search_sim=search_sim, ga_operators=ga_operators, known_optimum=known_optimum,
                convergence_rule=convergence_rule, lr_sensitivity=lr_sensitivity, plateau=plateau, run_audit=run_audit, data_checks=data_checks,
                final_check=final_check)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--only", nargs="*", default=None)
    p.add_argument("--list", action="store_true")
    a = p.parse_args()
    if a.list:
        for k, fn in SECTIONS.items():
            print(f"{k:18s} {fn.__doc__.splitlines()[0]}")
        return
    for name in (a.only or SECTIONS):
        SECTIONS[name]()
    with open(os.path.join(OUT, "validation.md"), "w") as out:
        out.write("# Validation experiments\n\nWritten by `python -m automl.validate`.\n\n")
        for name in SECTIONS:
            path = os.path.join(OUT, name + ".md")
            if os.path.exists(path):
                out.write(open(path).read() + "\n")


if __name__ == "__main__":
    main()
