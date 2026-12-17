"""Exact paired sign-flip comparisons on the five held-out recordings."""
import csv
from itertools import combinations, product
from pathlib import Path

import numpy as np
import torch

from .models import MODELS
from .plot_denoised import load_checkpoint
from .preprocessing import DEFAULT_RAW_DIR, FS, load_trial, trial_files, window

# Whole-trial MSE and Pearson r transcribed from the archived standardized plots,
# in trial order (19–23) and model order (A, B, C).
STANDARDIZED = [
    [(0.189, 0.906), (0.190, 0.902), (0.187, 0.902)],
    [(0.598, 0.640), (0.622, 0.615), (0.601, 0.633)],
    [(0.566, 0.662), (0.583, 0.647), (0.570, 0.656)],
    [(0.435, 0.763), (0.381, 0.792), (0.393, 0.780)],
    [(0.456, 0.746), (0.418, 0.768), (0.396, 0.780)],
]


@torch.inference_mode()
def score_checkpoints(directory, paths):
    scores = np.zeros((len(paths), len(MODELS), 2))
    models = [[load_checkpoint(directory / f"{name}_seed{seed}_best.pt", name)
               for seed in range(3)] for name in MODELS]
    for i, path in enumerate(paths):
        raw, raw_ref, imu = load_trial(path, normalize=False)
        normalized, reference, _ = load_trial(path, normalize=True)
        for j, checkpoints in enumerate(models):
            for model, normalize in checkpoints:
                x, m, _ = window(normalized if normalize else raw, reference, imu, stride=FS)
                output = np.concatenate([
                    model(torch.from_numpy(x[k:k+128]), torch.from_numpy(m[k:k+128])).numpy().ravel()
                    for k in range(0, len(x), 128)
                ]).astype(np.float64)
                y = reference[:len(output)]
                if not normalize:
                    output /= raw_ref.astype(np.float64).std() + 1e-8
                scores[i, j] += [np.mean((output-y)**2), np.corrcoef(output, y)[0, 1]]
        print(directory.name, path.stem, flush=True)
    return scores / 3


def main():
    paths = trial_files(DEFAULT_RAW_DIR)[-5:]
    assert [p.stem for p in paths] == [f"eeg_{i}" for i in range(19, 24)]
    signs = np.array(list(product((-1, 1), repeat=len(paths))))
    rows = []
    for setting, directory in (
        ("standardized", None),
        ("grid", Path("results_cnn_multiseed_grid_per_trial_eeg_normalization")),
        ("unet", Path("results_unet_fixed_hparams_normalized_inputs")),
    ):
        values = score_checkpoints(directory, paths) if directory else np.asarray(STANDARDIZED)
        for index, metric in enumerate(("mse", "pearson_r")):
            family = []
            for a, b in combinations(range(3), 2):
                gaps = values[:, a, index] - values[:, b, index]
                observed = abs(gaps.sum())
                p = np.mean(np.abs(signs @ gaps) >= observed - 1e-12)
                family.append(dict(setting=setting, metric=metric, comparison=f"{'ABC'[a]} vs {'ABC'[b]}",
                                   mean_difference=gaps.mean(), p_raw=p))
            adjusted = 0.0
            for rank, row in enumerate(sorted(family, key=lambda r: r["p_raw"])):
                adjusted = max(adjusted, min(1.0, (len(family)-rank) * row["p_raw"]))
                row["p_holm"] = adjusted
            rows.extend(family)
    with Path("final_report/paired_trial_pvalues.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
