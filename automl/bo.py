"""Bayesian optimisation with the package bayesian-optimization (bayes_opt 3.4, the package the
handout links to).

Search space: log2B in [4, 10] (a float; the network is trained with B = round(2 ** log2B), so
B in [16, 1024]) and activation in {relu, sigmoid, tanh} (the package's categorical parameter,
which it represents by one-hot coordinates in the Gaussian-process kernel). The batch size is
searched on a log scale because the effect of B on SGD depends on ratios of B.

The package's default surrogate is a Gaussian process with a Matern 5/2 kernel and the acquisition
function is upper confidence bound (kappa 2.576). Its default noise term alpha = 1e-6 treats every
value as exact; `noise` sets alpha to an assumed noise variance, divided by the variance of the
observed values because the package normalises y.
"""
import contextlib
import io
import math

import numpy as np
from bayes_opt import BayesianOptimization, acquisition

from .train import ACTIVATIONS, B_MAX, B_MIN

PBOUNDS = {"log2B": (math.log2(B_MIN), math.log2(B_MAX)), "activation": tuple(ACTIVATIONS)}


def b_from_log2(x):
    return int(min(B_MAX, max(B_MIN, round(2.0 ** float(x)))))


def run_bo(f, init_points=5, n_iter=25, seed=0, kappa=2.576, alpha=1e-6, verbose=2):
    """Maximise f(B, activation). Returns (log dict, printed progress table as text, optimizer)."""
    calls = []

    def black_box(log2B, activation):
        B = b_from_log2(log2B)
        y = float(f(B, activation))
        calls.append(dict(log2B=float(log2B), B=B, activation=activation, target=y))
        return y

    opt = BayesianOptimization(f=black_box, pbounds=PBOUNDS, random_state=seed, verbose=verbose,
                               allow_duplicate_points=True,
                               acquisition_function=acquisition.UpperConfidenceBound(kappa=kappa))
    opt.set_gp_params(alpha=alpha)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        opt.maximize(init_points=init_points, n_iter=n_iter)
    best = opt.max
    log = dict(init_points=init_points, n_iter=n_iter, seed=seed, kappa=kappa, alpha=alpha, calls=calls,
               result=dict(B=b_from_log2(best["params"]["log2B"]), activation=best["params"]["activation"],
                           log2B=float(best["params"]["log2B"]), fitness=float(best["target"])))
    return log, buf.getvalue(), opt


def posterior(opt, n=200):
    """GP mean and standard deviation over log2B for each activation, refitted on all probes."""
    xs = np.linspace(PBOUNDS["log2B"][0], PBOUNDS["log2B"][1], n)
    out = {}
    opt._gp.fit(opt.space.params, opt.space.target)
    for a in ACTIVATIONS:
        pts = np.array([opt.space.params_to_array({"log2B": x, "activation": a}) for x in xs])
        mu, sd = opt._gp.predict(pts, return_std=True)
        out[a] = (xs, mu, sd)
    return out
