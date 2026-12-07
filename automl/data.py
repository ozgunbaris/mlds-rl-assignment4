"""Digits (classes 0 to 9) of the course's Federated EMNIST files, an 80/20 split and the test set.

The course data is `train_data.npy` and `test_data.npy` of Assignment 3 (pickled object arrays:
train_data[client]['images'|'labels'], test_data[0]['images'|'labels']). The user confirmed that this
folder is the Assignment 4 dataset. Digits are the labels 0 to 9 in LEAF order. Pixels are float32 in
[0, 1] with a white page (1); the network receives 1 - x so that the page is 0 and ink is 1.
"""
import os
import warnings
from dataclasses import dataclass

import numpy as np
import torch

N_CLASSES = 10
N_PIXELS = 784


def default_data_dir():
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return os.environ.get("FEMNIST_DIR", os.path.join(here, "data"))


def load_digits(data_dir=None):
    """Return (x_train, y_train, x_test, y_test, writer_train) as numpy arrays, digits only.

    The training images of all writers are pooled, because the assignment treats them as one
    training set; writer_train keeps the writer id of every training image for the checks.
    """
    data_dir = data_dir or default_data_dir()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        train = np.load(os.path.join(data_dir, "train_data.npy"), allow_pickle=True)
        test = np.load(os.path.join(data_dir, "test_data.npy"), allow_pickle=True)
    xs, ys, ws = [], [], []
    for k, c in enumerate(train):
        x = np.stack([np.asarray(a, dtype=np.float32) for a in c["images"]]).reshape(-1, N_PIXELS)
        y = np.asarray(c["labels"], dtype=np.int64).reshape(-1)
        keep = y < N_CLASSES
        xs.append(x[keep]); ys.append(y[keep]); ws.append(np.full(int(keep.sum()), k))
    xt = np.stack([np.asarray(a, dtype=np.float32) for a in test[0]["images"]]).reshape(-1, N_PIXELS)
    yt = np.asarray(test[0]["labels"], dtype=np.int64).reshape(-1)
    keep = yt < N_CLASSES
    return np.concatenate(xs), np.concatenate(ys), xt[keep], yt[keep], np.concatenate(ws)


def stratified_split(y, val_frac=0.2, seed=0):
    """Indices of an 80/20 split that keeps every class's share: round(val_frac * n_c) validation
    images per class c (at least 1 when the class has 2 or more images)."""
    rng = np.random.default_rng([seed, 17])
    tr, va = [], []
    for c in np.unique(y):
        idx = np.flatnonzero(y == c)
        idx = idx[rng.permutation(len(idx))]
        n_val = int(round(val_frac * len(idx)))
        if len(idx) >= 2:
            n_val = min(max(n_val, 1), len(idx) - 1)
        va.append(idx[:n_val]); tr.append(idx[n_val:])
    return np.sort(np.concatenate(tr)), np.sort(np.concatenate(va))


@dataclass
class Split:
    x_tr: torch.Tensor
    y_tr: torch.Tensor
    x_va: torch.Tensor
    y_va: torch.Tensor
    x_te: torch.Tensor
    y_te: torch.Tensor
    meta: dict

    def train_val(self):
        """Training and validation images together, for the final model of each method."""
        return torch.cat([self.x_tr, self.x_va]), torch.cat([self.y_tr, self.y_va])


def build_split(data_dir=None, split_seed=0, raw=None):
    x, y, xt, yt, w = raw if raw is not None else load_digits(data_dir)
    tr, va = stratified_split(y, 0.2, split_seed)
    t = lambda a: torch.from_numpy(1.0 - a)
    meta = dict(n_train=int(len(tr)), n_val=int(len(va)), n_test=int(len(yt)), split_seed=split_seed,
                writers=int(len(np.unique(w))))
    return Split(t(x[tr]), torch.from_numpy(y[tr]), t(x[va]), torch.from_numpy(y[va]),
                 t(xt), torch.from_numpy(yt), meta)
