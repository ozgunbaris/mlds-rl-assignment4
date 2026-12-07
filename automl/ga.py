"""Genetic algorithm with roulette-wheel parent selection, one-point crossover and age-based
survivor selection, written with numpy only.

Chromosome: 12 bits. Bits 0-1 code the activation (00 relu, 01 sigmoid, 10 tanh; 11 is not a valid
activation and is repaired, see `decode`). Bits 2-11 hold an integer v in 0..1023 that codes the batch
size on a logarithmic scale, B = round(16 * 64 ** (v / 1023)), so B = 16 at v = 0 and B = 1024 at
v = 1023, and each doubling of B takes the same number of codes (170.5).

One generation:
1. Every individual has a fitness (the black-box f, cached) and an age (generations survived).
2. Parent selection (roulette rule): an individual is drawn with probability proportional to its
   selection weight. With scaling 'raw' the weight is the fitness itself. With 'window' it is
   f - min(f) + eps * (max(f) - min(f) + 1e-12), so the worst individual keeps a small chance.
3. Each pair of parents produces one child by one-point crossover with probability pc (cut point
   uniform in 1..11: the child takes bits [0, cut) from parent 1 and [cut, 12) from parent 2),
   otherwise a copy of parent 1; then every bit flips with probability pm.
4. Age-based survivor selection: all individuals age by 1, the n_offspring oldest are removed (ties:
   lower fitness first) and the children enter with age 0. The population size never changes, and
   with n_offspring = N / L every individual lives exactly L generations.
"""
import math
from dataclasses import asdict, dataclass, field

import numpy as np

from .train import ACTIVATIONS, B_MAX, B_MIN

N_BITS = 12
ACT_BITS = 2
B_BITS = 10
B_CODES = 2 ** B_BITS


def b_from_code(v):
    return int(round(B_MIN * (B_MAX / B_MIN) ** (v / (B_CODES - 1))))


def code_from_b(B):
    return int(round((B_CODES - 1) * math.log(B / B_MIN) / math.log(B_MAX / B_MIN)))


def bits_to_int(bits):
    return int("".join(str(int(b)) for b in bits), 2) if len(bits) else 0


def int_to_bits(v, n):
    return np.array([int(c) for c in format(int(v), f"0{n}b")], dtype=np.int8)


def encode(B, activation):
    return np.concatenate([int_to_bits(ACTIVATIONS.index(activation), ACT_BITS), int_to_bits(code_from_b(B), B_BITS)])


def decode(bits):
    """(B, activation index or None). None marks the invalid activation code 3."""
    a = bits_to_int(bits[:ACT_BITS])
    return b_from_code(bits_to_int(bits[ACT_BITS:])), (a if a < len(ACTIVATIONS) else None)


def repair(bits, rng):
    """Replace the invalid activation code 11 by a uniformly drawn valid code. Returns (bits, repaired)."""
    if decode(bits)[1] is not None:
        return bits, False
    bits = bits.copy()
    bits[:ACT_BITS] = int_to_bits(rng.integers(len(ACTIVATIONS)), ACT_BITS)
    return bits, True


def selection_weights(f, scaling="window", eps=0.05):
    f = np.asarray(f, dtype=float)
    if not np.all(np.isfinite(f)) or np.any(f < 0):
        raise ValueError("fitness must be finite and non-negative")
    if scaling == "raw":
        w = f.copy()
    elif scaling == "window":
        span = f.max() - f.min()
        w = f - f.min() + eps * (span + 1e-12)
    else:
        raise ValueError(scaling)
    if w.sum() <= 0:              # all weights zero (every model failed): draw uniformly
        w = np.ones_like(w)
    return w / w.sum()


def roulette(p, rng, n):
    """n independent spins of a wheel whose sectors have widths p (cumulative sums + uniform draw)."""
    c = np.cumsum(p)
    c[-1] = 1.0
    return np.searchsorted(c, rng.random(n), side="right")


def one_point_crossover(p1, p2, cut):
    if not 1 <= cut <= N_BITS - 1:
        raise ValueError("cut must be in 1..11")
    return np.concatenate([p1[:cut], p2[cut:]])


def mutate(bits, pm, rng):
    flip = rng.random(len(bits)) < pm
    out = bits.copy()
    out[flip] ^= 1
    return out, int(flip.sum())


@dataclass
class GAConfig:
    pop_size: int = 12
    n_offspring: int = 4        # children per generation = individuals removed by age
    generations: int = 15
    pc: float = 0.9
    pm: float = 1.0 / N_BITS
    scaling: str = "window"
    eps: float = 0.05
    seed: int = 0


@dataclass
class Individual:
    bits: np.ndarray
    age: int = 0
    uid: int = 0
    parents: tuple = ()
    born: int = 0
    fitness: float = float("nan")

    @property
    def B(self):
        return decode(self.bits)[0]

    @property
    def activation(self):
        return ACTIVATIONS[decode(self.bits)[1]]


def run_ga(f, cfg, on_generation=None, f_batch=None):
    """Maximise f(B, activation). Returns a log dict with one entry per generation and every individual.

    f_batch, if given, receives the list of (B, activation) of a generation's unscored members before
    f is asked for them (used to train them in parallel). It does not draw from the GA's random
    generator, so the GA's choices are the same with and without it."""
    if not 1 <= cfg.n_offspring <= cfg.pop_size:
        raise ValueError("n_offspring must be in 1..pop_size")
    rng = np.random.default_rng(cfg.seed)
    uid = 0
    pop = []
    for _ in range(cfg.pop_size):
        bits, _ = repair(rng.integers(0, 2, N_BITS).astype(np.int8), rng)
        pop.append(Individual(bits=bits, uid=uid, born=0)); uid += 1
    log = dict(config=asdict(cfg), generations=[], individuals=[], repairs=0, flips=0, crossovers=0, copies=0)

    def score(ind):
        if math.isnan(ind.fitness):
            ind.fitness = float(f(ind.B, ind.activation))
        return ind.fitness

    for gen in range(cfg.generations + 1):
        if f_batch is not None:
            f_batch([(i.B, i.activation) for i in pop if math.isnan(i.fitness)])
        fit = np.array([score(i) for i in pop])
        best = int(np.argmax(fit))
        log["generations"].append(dict(
            generation=gen, mean=float(fit.mean()), max=float(fit.max()), min=float(fit.min()),
            best_B=pop[best].B, best_activation=pop[best].activation, best_age=pop[best].age,
            members=[dict(uid=i.uid, B=i.B, activation=i.activation, age=i.age, fitness=i.fitness,
                          parents=list(i.parents), born=i.born) for i in pop]))
        if on_generation:
            on_generation(gen, pop)
        if gen == cfg.generations:
            break
        p = selection_weights(fit, cfg.scaling, cfg.eps)
        children = []
        for _ in range(cfg.n_offspring):
            a, b = roulette(p, rng, 2)
            if rng.random() < cfg.pc:
                cut = int(rng.integers(1, N_BITS))
                child = one_point_crossover(pop[a].bits, pop[b].bits, cut); log["crossovers"] += 1
            else:
                child = pop[a].bits.copy(); log["copies"] += 1
            child, nflip = mutate(child, cfg.pm, rng); log["flips"] += nflip
            child, rep = repair(child, rng); log["repairs"] += int(rep)
            children.append(Individual(bits=child, uid=uid, parents=(pop[a].uid, pop[b].uid), born=gen + 1)); uid += 1
        for ind in pop:
            ind.age += 1
        order = sorted(range(len(pop)), key=lambda i: (-pop[i].age, pop[i].fitness))  # oldest first, then weakest
        dead = set(order[:cfg.n_offspring])
        pop = [ind for i, ind in enumerate(pop) if i not in dead] + children
    last = log["generations"][-1]
    log["result"] = dict(B=last["best_B"], activation=last["best_activation"], fitness=last["max"])
    seen = {}
    for g in log["generations"]:
        for m in g["members"]:
            seen[m["uid"]] = m
    log["individuals"] = list(seen.values())
    ever = max(seen.values(), key=lambda m: m["fitness"])
    log["best_ever"] = dict(B=ever["B"], activation=ever["activation"], fitness=ever["fitness"], uid=ever["uid"])
    return log
