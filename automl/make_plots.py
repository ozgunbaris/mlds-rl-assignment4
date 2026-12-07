"""Figures of the report: python -m automl.make_plots (writes results/figures/*.png)."""
import json
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .train import ACTIVATIONS

RES = "results"
FIG = os.path.join(RES, "figures")
COL = {"relu": "#1f77b4", "sigmoid": "#2ca02c", "tanh": "#d62728"}
plt.rcParams.update({"font.size": 10, "axes.titlesize": 10, "legend.fontsize": 8.5, "figure.dpi": 100})


def save(fig, name):
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(os.path.join(FIG, name), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", os.path.join(FIG, name))


def load(path):
    p = os.path.join(RES, path)
    return json.load(open(p)) if os.path.exists(p) else None


def grid_stats():
    g = pd.read_csv(os.path.join(RES, "grid", "grid.csv"))
    return g.groupby(["activation", "B"])["f"].agg(["mean", "std"]).reset_index()


def fig_ga():
    log = load("ga/ga_log.json")
    if not log:
        return
    gens = log["generations"]
    x = [g["generation"] for g in gens]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.9), gridspec_kw=dict(width_ratios=[1, 1.2]))
    a = ax[0]
    a.fill_between(x, [g["min"] for g in gens], [g["max"] for g in gens], color="0.85", label="range of the population")
    a.plot(x, [g["mean"] for g in gens], "-o", ms=3, color="C0", label="average fitness")
    a.plot(x, [g["max"] for g in gens], "-s", ms=3, color="C3", label="highest fitness")
    best = np.maximum.accumulate([g["max"] for g in gens])
    a.plot(x, best, ":", color="k", lw=1, label="highest fitness so far")
    a.set_xlabel("generation"); a.set_ylabel("validation macro-F1 (fitness)"); a.grid(alpha=0.3)
    a.set_title("Fitness of the GA population (12 individuals)")
    a.legend(loc="lower right")
    # non-standard: every living individual at (generation, B); colour = activation; filled = born in that
    # generation, hollow = survivor (ring size grows with age); grey lines join a child to its two parents
    a = ax[1]
    where = {}
    for g in gens:
        for m in g["members"]:
            where[(m["uid"], g["generation"])] = m["B"]
    for g in gens:
        x0 = g["generation"]
        for m in g["members"]:
            if m["born"] == x0 and m["parents"] and x0 > 0:
                for pu in set(m["parents"]):
                    yb = where.get((pu, x0 - 1))
                    if yb is not None:
                        a.plot([x0 - 1, x0], [yb, m["B"]], "-", color="0.75", lw=0.6, zorder=1)
    for g in gens:
        x0 = g["generation"]
        for m in g["members"]:
            jitter = 0.12 * ((m["uid"] * 7919) % 5 - 2) / 2
            if m["born"] == x0:
                a.scatter(x0 + jitter, m["B"], s=26, color=COL[m["activation"]], edgecolor="k", lw=0.4, zorder=3)
            else:
                a.scatter(x0 + jitter, m["B"], s=26 + 22 * m["age"], facecolor="none", edgecolor=COL[m["activation"]],
                          lw=0.9, zorder=2)
    a.set_yscale("log", base=2); a.set_ylim(13, 1250)
    a.set_yticks([16, 32, 64, 128, 256, 512, 1024]); a.set_yticklabels([16, 32, 64, 128, 256, 512, 1024])
    a.set_xlabel("generation"); a.set_ylabel("batch size B")
    for act in ACTIVATIONS:
        a.scatter([], [], color=COL[act], label=f"{act} (newborn)", s=26, edgecolor="k", lw=0.4)
    a.scatter([], [], facecolor="none", edgecolor="0.3", s=48, label="survivor, age 1")
    a.scatter([], [], facecolor="none", edgecolor="0.3", s=70, label="survivor, age 2")
    a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3, fontsize=7.5, frameon=False)
    a.set_title("Population map: who lives in each generation, and their parents")
    a.grid(alpha=0.3)
    for axx in ax:
        axx.set_xticks(range(0, len(gens), 3))
    fig.tight_layout()
    save(fig, "ga_fitness.png")


def last_B(gens, uid, gen):
    for m in gens[gen]["members"]:
        if m["uid"] == uid:
            return m["B"]
    for g in gens:
        for m in g["members"]:
            if m["uid"] == uid:
                return m["B"]
    return np.nan


def fig_bo():
    log = load("bo/bo_log.json")
    if not log:
        return
    st = grid_stats()
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.3), sharey=True)
    calls = log["calls"]
    lo = min(min(c["target"] for c in calls), st["mean"].min()) - 0.004
    for ax, act in zip(axes, ACTIVATIONS):
        p = log["posterior"][act]
        xs, mu, sd = np.array(p["log2B"]), np.array(p["mean"]), np.array(p["sd"])
        ax.fill_between(2 ** xs, mu - 2 * sd, mu + 2 * sd, color=COL[act], alpha=0.15, label="GP mean +- 2 sd")
        ax.plot(2 ** xs, mu, color=COL[act], lw=1.5)
        s = st[st.activation == act]
        ax.errorbar(s["B"], s["mean"], yerr=s["std"], fmt="k.", ms=4, lw=0.8, capsize=2, label="grid: 3-seed mean +- sd")
        for i, c in enumerate(calls, start=1):
            if c["activation"] == act:
                ax.scatter(c["B"], c["target"], marker="x", color=COL[act], s=30, zorder=4)
                ax.annotate(str(i), (c["B"], c["target"]), textcoords="offset points", xytext=(3, 3), fontsize=6.5)
        if log["result"]["activation"] == act:
            ax.scatter(log["result"]["B"], log["result"]["fitness"], s=150, facecolor="none", edgecolor="k", lw=1.2,
                       zorder=5, label="BO result")
        ax.set_xscale("log", base=2); ax.set_xticks([16, 64, 256, 1024]); ax.set_xticklabels([16, 64, 256, 1024])
        ax.set_title(f"{act}: probes (x, numbered in order)"); ax.set_xlabel("batch size B"); ax.grid(alpha=0.3)
        ax.set_ylim(lo, max(st["mean"].max(), max(c["target"] for c in calls)) + 0.006)
    axes[0].set_ylabel("validation macro-F1")
    axes[0].legend(loc="lower left", fontsize=7)
    fig.tight_layout()
    save(fig, "bo_posterior.png")


def fig_final():
    fj = load("final/final.json")
    if not fj:
        return
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.1), sharey=True)
    for ax, m in zip(axes, ["ga", "bo"]):
        d = fj[m]
        for i, r in enumerate(d["runs"]):
            ax.plot(r["epoch"], r["train_f1"], color="C0" if i == 0 else "0.7", lw=1.4 if i == 0 else 0.7,
                    label="seed 0" if i == 0 else ("seeds 1-4" if i == 1 else None), zorder=3 if i == 0 else 1)
        ax.axhline(d["test_f1_seed0"], color="C3", ls="--", lw=1, label=f"test F1, seed 0 = {d['test_f1_seed0']:.4f}")
        ax.set_xlabel("training epoch"); ax.grid(alpha=0.3)
        ax.set_title(f"{m.upper()} choice: B = {d['B']}, {d['activation']}, {d['epochs']} epochs on train + validation")
        ax.legend(loc="lower right")
        if d["epochs"] > 200:
            ax.set_xscale("log")
    axes[0].set_ylabel("training macro-F1")
    axes[0].set_ylim(0.85, 1.002)
    fig.tight_layout()
    save(fig, "final_training.png")


def fig_sim():
    num = load("validation/search_sim.json")
    if not num:
        return
    # regrets are not stored per run in the summary; plot bars of the summary numbers
    labels = [k for k in num if isinstance(num[k], dict) and "regret_mean" in k or (isinstance(num[k], dict) and "regret_mean" in num[k])]
    labels = [k for k in num if isinstance(num[k], dict) and "regret_mean" in num[k]]
    fig, ax = plt.subplots(figsize=(6, 3))
    y = np.arange(len(labels))
    ax.barh(y, [num[k]["within_noise"] for k in labels], color="C0")
    ax.set_yticks(y); ax.set_yticklabels([f"{k} ({num[k]['evals_median']:.0f} trainings)" for k in labels])
    ax.set_xlabel("share of 100 runs whose result is tied with the best candidate"); ax.set_xlim(0, 1); ax.grid(alpha=0.3, axis="x")
    fig.tight_layout()
    save(fig, "search_sim.png")


def main():
    fig_ga(); fig_bo(); fig_final(); fig_sim()


if __name__ == "__main__":
    main()
