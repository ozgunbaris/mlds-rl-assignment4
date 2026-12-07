"""The network, minibatch SGD, the macro-F1 score and the black-box fitness f(B, activation).

f(B, activation) trains a 784-128-10 network with plain minibatch SGD on the 80% training split
until it has converged and returns the best validation macro-F1. This is "the validation F1 score at
the convergence of the model" of the handout. Convergence is counted in SGD steps, not epochs: the run
stops when the validation macro-F1 has not risen by more than min_delta during the last
`patience_steps` steps (and at least `min_patience_epochs` epochs), or after `max_steps` steps. An
epoch of B = 1024 holds 8 steps whereas an epoch of B = 16 holds 476, so a patience in epochs would
stop large batches long before they converge. A run with a non-finite loss stops and returns its best
score so far.
"""
import math
import time
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn.functional as F

from .data import N_CLASSES, N_PIXELS

ACTIVATIONS = ("relu", "sigmoid", "tanh")
B_MIN, B_MAX = 16, 1024
HIDDEN = 128
_ACT = {"relu": torch.relu, "sigmoid": torch.sigmoid, "tanh": torch.tanh}


def macro_f1(y_true, y_pred, n_classes=N_CLASSES):
    """Unweighted mean over the classes of F1_c = 2 TP_c / (2 TP_c + FP_c + FN_c).

    A class that never occurs and is never predicted has F1 = 0 here (TP = FP = FN = 0); this matches
    scikit-learn with zero_division=0. Every class occurs in the validation and test sets of this data.
    """
    y_true = torch.as_tensor(y_true).long()
    y_pred = torch.as_tensor(y_pred).long()
    cm = torch.bincount(y_true * n_classes + y_pred, minlength=n_classes * n_classes).reshape(n_classes, n_classes)
    tp = cm.diag().double()
    fp = cm.sum(0).double() - tp
    fn = cm.sum(1).double() - tp
    den = 2 * tp + fp + fn
    f1 = torch.where(den > 0, 2 * tp / den.clamp(min=1), torch.zeros_like(den))
    return float(f1.mean())


class MLP(torch.nn.Module):
    def __init__(self, activation):
        super().__init__()
        if activation not in _ACT:
            raise ValueError(f"activation must be one of {ACTIVATIONS}")
        self.act = _ACT[activation]
        self.fc1 = torch.nn.Linear(N_PIXELS, HIDDEN)
        self.fc2 = torch.nn.Linear(HIDDEN, N_CLASSES)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


def check_hparams(B, activation):
    """Validate a candidate; B must be an integer in [16, 1024]."""
    if activation not in ACTIVATIONS:
        raise ValueError(f"activation {activation!r} is not one of {ACTIVATIONS}")
    if isinstance(B, bool) or not float(B).is_integer():
        raise ValueError(f"B = {B} is not an integer")
    B = int(B)
    if not B_MIN <= B <= B_MAX:
        raise ValueError(f"B = {B} is outside [{B_MIN}, {B_MAX}]")
    return B


@dataclass
class TrainConfig:
    lr: float = 0.1                 # plain SGD, no momentum, no weight decay
    patience_steps: int = 3000      # SGD steps without a validation-F1 gain larger than min_delta
    min_patience_epochs: int = 10
    max_steps: int = 150000          # a safety stop; every reported run converged before it
    eval_every_steps: int = 100     # validation is scored at the end of an epoch once 100 steps have passed
    min_delta: float = 1e-4
    seed: int = 0


@torch.no_grad()
def evaluate(model, x, y):
    logits = model(x)
    loss = float(F.cross_entropy(logits, y))
    return loss, macro_f1(y, logits.argmax(1))


def train(B, activation, x_tr, y_tr, cfg, x_va=None, y_va=None, epochs=None, drop_last=False, record_train=True):
    """Minibatch SGD with batch size B. With validation data: stop at convergence (see module doc)
    and restore the best-validation weights. Without: train exactly `epochs` epochs.

    Every epoch visits each training image once in a fresh random order; the last batch of an epoch
    holds the n mod B remaining images (kept unless drop_last). Returns (model, history dict).
    """
    B = check_hparams(B, activation)
    g = torch.Generator().manual_seed(int(cfg.seed))
    torch.manual_seed(int(cfg.seed))
    model = MLP(activation)
    opt = torch.optim.SGD(model.parameters(), lr=cfg.lr)
    n = len(y_tr)
    hist = dict(epoch=[], train_loss=[], train_f1=[], val_loss=[], val_f1=[], seconds=[], steps=[])
    best, best_state, best_epoch, best_step = -1.0, None, 0, 0
    if n == 0:
        raise ValueError("no training images")
    if epochs is not None and epochs < 1:
        raise ValueError("epochs must be at least 1")
    steps_per_epoch = n // B if drop_last else math.ceil(n / B)
    if steps_per_epoch == 0:          # drop_last with B > n would never take a step
        raise ValueError(f"B = {B} exceeds the {n} training images and drop_last discards the only batch")
    n_epochs = epochs if epochs is not None else math.ceil(cfg.max_steps / steps_per_epoch)
    steps, stop_reason, t0, last_eval = 0, "step limit", time.time(), 0
    for ep in range(1, n_epochs + 1):
        model.train()
        perm = torch.randperm(n, generator=g)
        finite = True
        for i in range(0, n, B):
            idx = perm[i:i + B]
            if drop_last and len(idx) < B:
                continue
            loss = F.cross_entropy(model(x_tr[idx]), y_tr[idx])
            if not torch.isfinite(loss):
                finite = False
                break
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            steps += 1
        due = (epochs is not None or ep == n_epochs or steps - last_eval >= cfg.eval_every_steps
               or not finite or not math.isfinite(float(loss.detach())))
        if not due and x_va is not None:
            continue
        last_eval = steps
        model.eval()
        tl, tf = evaluate(model, x_tr, y_tr) if record_train else (float(loss.detach()), float("nan"))
        hist["epoch"].append(ep); hist["train_loss"].append(tl); hist["train_f1"].append(tf)
        hist["seconds"].append(time.time() - t0); hist["steps"].append(steps)
        if x_va is not None:
            vl, vf = evaluate(model, x_va, y_va)
            hist["val_loss"].append(vl); hist["val_f1"].append(vf)
        if not finite or not math.isfinite(tl):
            stop_reason = "non-finite loss"
            break
        if x_va is not None and epochs is None:
            if vf > best + cfg.min_delta:
                best, best_epoch, best_step = vf, ep, steps
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
            elif steps - best_step >= cfg.patience_steps and ep - best_epoch >= cfg.min_patience_epochs:
                stop_reason = "converged"
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    if x_va is not None and epochs is not None:      # fixed number of epochs: report the best validation value seen
        best = max(hist["val_f1"]) if hist["val_f1"] else 0.0
        best_epoch = hist["epoch"][int(np.argmax(hist["val_f1"]))] if hist["val_f1"] else 0
    hist.update(best_val_f1=max(best, 0.0) if x_va is not None else None, best_epoch=best_epoch, best_step=best_step,
                stop_reason=stop_reason, B=B, activation=activation, config=asdict(cfg),
                total_seconds=time.time() - t0)
    return model, hist


def fitness(B, activation, split, cfg=None):
    """The black-box function of both methods: best validation macro-F1 at convergence."""
    cfg = cfg or TrainConfig()
    _, h = train(B, activation, split.x_tr, split.y_tr, cfg, split.x_va, split.y_va, record_train=False)
    return h["best_val_f1"], h


class CachedFitness:
    """f(B, activation) with a cache: a candidate that was already trained is not trained again.
    The cache key includes the seed, so a cached value equals a new evaluation exactly."""

    def __init__(self, split, cfg=None, store=None):
        self.split, self.cfg = split, cfg or TrainConfig()
        self.store = {} if store is None else store
        self.calls = self.trainings = 0

    def __call__(self, B, activation):
        B = check_hparams(B, activation)   # 64.5 or 1025 raise here instead of reaching the cache
        key = (B, activation, self.cfg.seed)
        self.calls += 1
        if key not in self.store:
            self.trainings += 1
            f, h = fitness(B, activation, self.split, self.cfg)
            self.store[key] = dict(f=f, best_epoch=h["best_epoch"], best_step=h["best_step"], epochs=len(h["epoch"]),
                                   stop=h["stop_reason"], seconds=h["total_seconds"])
        return self.store[key]["f"]
