"""Mechanical checks. Run with: python -m pytest tests -q

The experiments that test the behaviour of the methods are in automl/validate.py.
"""
import math
import os

import numpy as np
import pytest
import torch

from automl import data, ga
from automl.bo import b_from_log2, run_bo
from automl.train import ACTIVATIONS, B_MAX, B_MIN, MLP, TrainConfig, check_hparams, macro_f1, train

HAVE_DATA = os.path.exists(os.path.join(data.default_data_dir(), "train_data.npy"))
needs_data = pytest.mark.skipif(not HAVE_DATA, reason="put train_data.npy and test_data.npy in data/")


def test_macro_f1_matches_scikit_learn():
    from sklearn.metrics import f1_score
    rng = np.random.default_rng(0)
    for _ in range(20):
        y = rng.integers(0, 10, 300)
        p = np.where(rng.random(300) < 0.6, y, rng.integers(0, 10, 300))
        p[p == 3] = 4                                   # class 3 is never predicted
        assert abs(macro_f1(y, p) - f1_score(y, p, average="macro", labels=range(10), zero_division=0)) < 1e-12
    y = np.repeat(np.arange(10), 10)
    assert macro_f1(y, y) == 1.0 and macro_f1(y, (y + 1) % 10) == 0.0


def test_hyperparameter_bounds():
    assert check_hparams(16, "relu") == 16 and check_hparams(1024.0, "tanh") == 1024
    for B in [15, 1025, 64.5, True]:
        with pytest.raises(ValueError):
            check_hparams(B, "relu")
    with pytest.raises(ValueError):
        check_hparams(64, "softplus")


def test_encoding_covers_both_ends_and_round_trips():
    assert ga.b_from_code(0) == B_MIN and ga.b_from_code(ga.B_CODES - 1) == B_MAX
    bs = [ga.b_from_code(v) for v in range(ga.B_CODES)]
    assert all(B_MIN <= b <= B_MAX for b in bs) and bs == sorted(bs)
    for B in [16, 17, 64, 100, 512, 1000, 1024]:
        for a in ACTIVATIONS:
            b2, ai = ga.decode(ga.encode(B, a))
            assert ACTIVATIONS[ai] == a and abs(math.log(b2 / B)) <= math.log(64) / 1023 / 2 + math.log(1 + 1 / B)
    assert b_from_log2(4.0) == 16 and b_from_log2(10.0) == 1024 and b_from_log2(9.99999) == 1024


def test_crossover_mutation_and_repair():
    rng = np.random.default_rng(0)
    p1, p2 = np.zeros(12, np.int8), np.ones(12, np.int8)
    for cut in range(1, 12):
        c = ga.one_point_crossover(p1, p2, cut)
        assert c[:cut].sum() == 0 and c[cut:].sum() == 12 - cut
    with pytest.raises(ValueError):
        ga.one_point_crossover(p1, p2, 0)
    same, n = ga.mutate(p1, 0.0, rng)
    assert n == 0 and np.array_equal(same, p1)
    bad = np.array([1, 1] + [0] * 10, np.int8)
    fixed, rep = ga.repair(bad, rng)
    assert rep and ga.decode(fixed)[1] is not None and np.array_equal(fixed[2:], bad[2:])


def test_selection_weights_edge_cases():
    w = ga.selection_weights([0.5, 0.5, 0.5], "window")
    assert np.allclose(w, 1 / 3)                         # equal fitness: uniform wheel
    assert np.allclose(ga.selection_weights([0, 0, 0], "raw"), 1 / 3)   # every model failed
    w = ga.selection_weights([0.90, 0.95, 1.00], "window", eps=0.05)
    assert w[0] > 0 and w[2] / w[0] == pytest.approx(1.05 / 0.05)
    with pytest.raises(ValueError):
        ga.selection_weights([0.5, float("nan")], "raw")


def test_age_based_replacement_keeps_size_and_bounds_age():
    cfg = ga.GAConfig(pop_size=10, n_offspring=5, generations=12, seed=3)
    log = ga.run_ga(lambda B, a: 1.0 / (1 + abs(math.log2(B) - 6)), cfg)
    for g in log["generations"]:
        assert len(g["members"]) == 10
        assert max(m["age"] for m in g["members"]) <= cfg.pop_size // cfg.n_offspring - 1
    assert log["generations"][-1]["generation"] == 12


def test_ga_is_reproducible_and_batch_hook_changes_nothing():
    f = lambda B, a: {"relu": 0.9, "sigmoid": 0.8, "tanh": 0.95}[a] - 0.01 * (math.log2(B) - 6) ** 2
    a = ga.run_ga(f, ga.GAConfig(seed=5))
    seen = []
    b = ga.run_ga(f, ga.GAConfig(seed=5), f_batch=seen.extend)
    assert a["generations"] == b["generations"] and len(seen) > 0


def test_bo_finds_the_optimum_of_a_smooth_function():
    f = lambda B, a: {"relu": 0.9, "sigmoid": 0.8, "tanh": 0.95}[a] - 0.01 * (math.log2(B) - 6) ** 2
    log, text, _ = run_bo(f, init_points=5, n_iter=20, seed=0, verbose=0)
    assert log["result"]["activation"] == "tanh" and 45 <= log["result"]["B"] <= 91


def test_mlp_activation_and_training_reduces_loss():
    torch.manual_seed(0)
    x = torch.rand(200, 784)
    y = torch.randint(0, 10, (200,))
    for a in ACTIVATIONS:
        m, h = train(1024, a, x, y, TrainConfig(lr=0.02), epochs=40)  # one full-batch step per epoch (n < B)
        assert h["steps"][-1] == 40 and h["train_loss"][-1] < h["train_loss"][0]
    m, h = train(16, "relu", x, y, TrainConfig(lr=0.1), epochs=1)
    assert h["steps"][-1] == math.ceil(200 / 16)                          # last partial batch is used
    m, h = train(16, "relu", x, y, TrainConfig(lr=0.1), epochs=1, drop_last=True)
    assert h["steps"][-1] == 200 // 16


def test_divergence_stops_the_run():
    x = torch.rand(100, 784); y = torch.randint(0, 10, (100,))
    _, h = train(16, "relu", x, y, TrainConfig(lr=float("inf"), max_steps=500), x, y)
    assert h["stop_reason"] == "non-finite loss" and h["best_val_f1"] >= 0


@needs_data
def test_split_is_stratified_disjoint_and_test_untouched():
    x, y, xt, yt, w = data.load_digits()
    tr, va = data.stratified_split(y)
    assert len(np.intersect1d(tr, va)) == 0 and len(tr) + len(va) == len(y)
    share = np.bincount(y[va], minlength=10) / np.bincount(y, minlength=10)
    assert np.all(np.abs(share - 0.2) < 0.002)
    assert set(np.unique(y)) == set(range(10)) and set(np.unique(yt)) == set(range(10))
    s = data.build_split()
    assert len(s.y_te) == len(yt) and torch.equal(s.x_te, torch.from_numpy(1.0 - xt))


def test_macro_f1_counts_a_class_that_is_predicted_but_absent():
    from sklearn.metrics import f1_score
    y = np.array([0, 0, 1, 1, 2, 2]); p = np.array([0, 9, 1, 1, 2, 2])     # class 9 absent from y, predicted once
    assert abs(macro_f1(y, p) - f1_score(y, p, average="macro", labels=range(10), zero_division=0)) < 1e-12


def tiny_split(seed=0, n=120):
    g = torch.Generator().manual_seed(seed)
    mk = lambda m: (torch.rand(m, 784, generator=g), torch.randint(0, 10, (m,), generator=g))
    (xa, ya), (xv, yv), (xt, yt) = mk(n), mk(40), mk(30)
    return data.Split(xa, ya, xv, yv, xt, yt, {})


def test_fitness_never_reads_the_test_data_and_is_deterministic():
    from automl.train import fitness
    cfg = TrainConfig(lr=0.05, max_steps=300, patience_steps=100)
    s = tiny_split()
    f1, _ = fitness(32, "tanh", s, cfg)
    s.x_te = torch.full_like(s.x_te, float("nan")); s.y_te = torch.full_like(s.y_te, -1)
    f2, _ = fitness(32, "tanh", s, cfg)
    assert f1 == f2                                          # test tensors replaced by garbage: same value


def test_cache_returns_the_trained_value_without_training_again():
    from automl.train import CachedFitness
    c = CachedFitness(tiny_split(), TrainConfig(lr=0.05, max_steps=200, patience_steps=100))
    a = c(64, "relu"); b = c(64.0, "relu")
    assert a == b and c.trainings == 1 and c.calls == 2


def test_training_rejects_impossible_settings():
    x = torch.rand(10, 784); y = torch.randint(0, 10, (10,))
    with pytest.raises(ValueError):
        train(16, "relu", x, y, TrainConfig(), epochs=1, drop_last=True)   # B > n and the partial batch dropped
    with pytest.raises(ValueError):
        train(16, "relu", x, y, TrainConfig(), epochs=0)
    with pytest.raises(ValueError):
        train(16, "relu", x[:0], y[:0], TrainConfig(), epochs=1)


def test_ga_with_uneven_lifespan_and_zero_generations():
    f = lambda B, a: 1.0 / (1 + abs(math.log2(B) - 6))
    log = ga.run_ga(f, ga.GAConfig(pop_size=12, n_offspring=5, generations=10, seed=2))
    assert all(len(g["members"]) == 12 for g in log["generations"])
    assert max(m["age"] for g in log["generations"] for m in g["members"]) <= math.ceil(12 / 5)
    log0 = ga.run_ga(f, ga.GAConfig(generations=0, seed=2))
    assert len(log0["generations"]) == 1 and log0["result"]["fitness"] == log0["generations"][0]["max"]
    with pytest.raises(ValueError):
        ga.run_ga(f, ga.GAConfig(pop_size=4, n_offspring=5))


def test_roulette_never_picks_a_zero_width_sector():
    rng = np.random.default_rng(0)
    p = np.array([0.5, 0.0, 0.5])
    assert 1 not in set(ga.roulette(p, rng, 100000))


def test_stratified_split_keeps_a_single_image_class_in_training():
    y = np.array([0] * 10 + [1] * 5 + [2])
    tr, va = data.stratified_split(y)
    assert 15 in tr and len(np.intersect1d(tr, va)) == 0 and set(y[va]) == {0, 1}


def test_bo_handles_a_constant_function():
    log, _, _ = run_bo(lambda B, a: 0.5, init_points=3, n_iter=4, seed=0, verbose=0)
    assert log["result"]["fitness"] == 0.5 and len(log["calls"]) == 7


def test_repeated_proposals_train_once():
    from automl.experiments import Cache
    c = Cache("/nonexistent/never_written.json")
    # BO proposals that round to the same batch size, and a GA child equal to its parent
    assert b_from_log2(6.0004) == b_from_log2(5.9996) == 64
    todo = c.missing([(64, "tanh", 0), (b_from_log2(6.0004), "tanh", 0), (64, "tanh", 1), (64, "relu", 0)])
    assert todo == [(64, "tanh", 0), (64, "tanh", 1), (64, "relu", 0)]
    with pytest.raises(ValueError):
        c.key(64.5, "tanh", 0)
