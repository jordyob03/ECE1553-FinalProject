import numpy as np
import torch
from torch.utils.data import TensorDataset

from .preprocessing import load_trial, trial_files, window


def build_datasets(raw_dir, n_test_trials=5, n_val_trials=3):
    """Split by whole trial to avoid leakage between overlapping windows.

    Last n_test_trials -> test; the n_val_trials before them -> validation
    (used to pick the best epoch); the rest -> train.
    """
    files = trial_files(raw_dir)
    n_train = len(files) - n_test_trials - n_val_trials
    parts = {"train": [], "val": [], "test": []}
    for i, f in enumerate(files):
        split = "train" if i < n_train else "val" if i < n_train + n_val_trials else "test"
        parts[split].append(window(*load_trial(f)))
    out = {}
    for split, lst in parts.items():
        X, M, Y = (torch.from_numpy(np.concatenate(z)) for z in zip(*lst))
        out[split] = TensorDataset(X, M, Y)
    return out
