"""Compare A, B and C with a shared multiseed grid and selectable EEG normalization."""

import argparse
from itertools import product
import json
import math
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import TensorDataset

from .dataset import build_datasets
from .evaluate import baseline, evaluate
from .models import MODELS
from .preprocessing import DEFAULT_RAW_DIR
from .train import fit, summarize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--per-trial-eeg", action="store_true",
                        help="Scale both EEG channels by each trial's reference EEG standard deviation")
    parser.add_argument("--screen-batches", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=5)
    args = parser.parse_args()
    if min(args.screen_batches, args.epochs) < 1:
        parser.error("Training budgets must be positive")

    if args.out is None:
        suffix = "per_trial_eeg_normalization" if args.per_trial_eeg else "normalized_inputs"
        args.out = Path(f"results_cnn_multiseed_grid_{suffix}")

    data = build_datasets(args.raw, normalize=args.per_trial_eeg)
    scale = 1.0
    normalized = data
    if not args.per_trial_eeg:
        scale = data["train"].tensors[0].std(correction=0).item()
        if not math.isfinite(scale) or scale <= 0:
            raise ValueError("No finite positive standard deviation for noisy training EEG")
        normalized = {}
        for split in ("train", "val"):
            eeg, imu, target = data[split].tensors
            normalized[split] = TensorDataset(eeg / scale, imu, target / scale)

    args.out.mkdir(parents=True)
    seeds = (0, 1, 2)
    settings = {
        "seeds": seeds, "screen_batches_per_run": args.screen_batches,
        "final_epochs": args.epochs, "batch_size": 64, "learning_rate": 0.001,
        "kernel_sizes": [5, 7], "strides": [1, 2], "dilations": [1, 2],
        "batch_norm": True,
        "eeg_normalization": "per-trial reference EEG std" if args.per_trial_eeg else "training noisy EEG std",
        "imu_standardization": "per axis and trial",
        "model_selection": "minimum mean validation MSE over the three screening seeds",
        "reported_mse_units": "normalized EEG squared" if args.per_trial_eeg else "raw EEG squared",
    }
    if not args.per_trial_eeg:
        settings["eeg_training_noisy_std"] = scale
    (args.out / "experiment_settings.json").write_text(json.dumps(settings, indent=2))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    grid = [dict(kernel_size=k, stride=s, dilation=d)
            for k, s, d in product((5, 7), (1, 2), (1, 2))]
    screening, selected = [], {}
    for name, cls in MODELS.items():
        means = []
        for config in grid:
            losses = []
            for seed in seeds:
                _, history, mse, epoch = fit(
                    cls, config, normalized, device, 1, 0.001, seed,
                    f"screen {name} {config} seed {seed}", max_batches=args.screen_batches,
                )
                losses.append(mse * scale ** 2)
                screening.append(dict(model=name, seed=seed, **config, val_mse=losses[-1],
                                      val_cc=history["val_cc"][epoch - 1]))
                pd.DataFrame(screening).to_csv(args.out / "grid_validation_per_seed.csv", index=False)
            means.append(sum(losses) / len(losses))
        index = min(range(len(grid)), key=means.__getitem__)
        selected[name] = grid[index]
    pd.DataFrame([dict(model=name, **config) for name, config in selected.items()]).to_csv(
        args.out / "selected_configurations.csv", index=False)

    rows = []
    histories = {name: {} for name in MODELS}
    for name, cls in MODELS.items():
        config = selected[name]
        for seed in seeds:
            model, history, mse, epoch = fit(
                cls, config, normalized, device, args.epochs, 0.001, seed, f"final {name} seed {seed}",
            )
            for key in ("train_loss", "val_mse"):
                history[key] = [value * scale ** 2 for value in history[key]]
            histories[name][seed] = history
            model.eeg_input_scale = scale
            metrics = evaluate(model, data["test"], device)
            rows.append(dict(model=name, seed=seed, **metrics, **config, best_epoch=epoch,
                             val_mse=mse * scale ** 2,
                             params=sum(p.numel() for p in model.parameters())))
            torch.save({
                "model_kwargs": {**config, "batch_norm": True, "eeg_input_scale": scale},
                "normalize": args.per_trial_eeg, "imu_standardized": True, "state_dict": model.state_dict(),
            }, args.out / f"{name}_seed{seed}_best.pt")
    summarize(rows, histories, baseline(data["test"]), baseline(data["val"]), args.out, len(seeds))


if __name__ == "__main__":
    main()
