import numpy as np
import torch
from torch.utils.data import TensorDataset

from .preprocessing import load_trial, trial_files, window


def build_datasets(raw_dir, n_test_trials=5):
    """Split by trial (last n_test_trials held out) to avoid leakage."""
    files = trial_files(raw_dir)
    parts = {"train": [], "test": []}
    for i, f in enumerate(files):
        split = "test" if i >= len(files) - n_test_trials else "train"
        parts[split].append(window(*load_trial(f)))
    out = {}
    for split, lst in parts.items():
        X, M, Y = (torch.from_numpy(np.concatenate(z)) for z in zip(*lst))
        out[split] = TensorDataset(X, M, Y)
    return out
