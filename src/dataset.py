import numpy as np
import torch
from torch.utils.data import TensorDataset

from .preprocessing import load_trial, trial_files, window


def build_datasets(raw_dir, n_test_trials=5, n_val_trials=3, normalize=False):
    """Hold out the last trials for testing and the preceding trials for validation."""
    files = trial_files(raw_dir)
    test_start = len(files) - n_test_trials
    val_start = test_start - n_val_trials
    if n_test_trials < 1 or n_val_trials < 0 or val_start < 1:
        raise ValueError("Trial counts must leave at least one training and one test trial")
    parts = {"train": [], "test": []}
    if n_val_trials:
        parts["val"] = []
    for i, f in enumerate(files):
        split = "test" if i >= test_start else "val" if i >= val_start else "train"
        parts[split].append(window(*load_trial(f, normalize=normalize)))
    out = {}
    for split, lst in parts.items():
        X, M, Y = (torch.from_numpy(np.concatenate(z)) for z in zip(*lst))
        out[split] = TensorDataset(X, M, Y)
    return out
