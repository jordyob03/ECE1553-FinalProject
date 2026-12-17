"""Benchmark standardized and grid-selected CNNs on one held-out window."""

import csv
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import torch

from .models import MODELS
from .preprocessing import DEFAULT_RAW_DIR, load_trial, trial_files, window


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    trial = trial_files(DEFAULT_RAW_DIR)[-5]
    x, m, _ = window(*load_trial(trial, normalize=True))
    inputs = torch.from_numpy(x[:1]), torch.from_numpy(m[:1])
    grid_dir = Path("results_cnn_multiseed_grid_per_trial_eeg_normalization")
    rows = []
    for name, cls in MODELS.items():
        for experiment, seeds in (("standardized", (0,)), ("grid", (0, 1, 2))):
            for seed in seeds:
                if experiment == "standardized":
                    # The archived experiment has metrics but no saved weights.
                    torch.manual_seed(seed)
                    model = cls(kernel_size=7, stride=1, dilation=1, batch_norm=True)
                else:
                    checkpoint = torch.load(grid_dir / f"{name}_seed{seed}_best.pt",
                                            map_location="cpu", weights_only=True)
                    model = cls(**checkpoint["model_kwargs"])
                    model.load_state_dict(checkpoint["state_dict"])
                model.eval()
                for _ in range(50):
                    model(*inputs)
                times = []
                for _ in range(300):
                    start = perf_counter_ns()
                    model(*inputs)
                    times.append((perf_counter_ns() - start) / 1e6)
                rows.append(dict(experiment=experiment, model=name, seed=seed,
                                 median_batch1_cpu_ms=median(times)))
    with (grid_dir / "cnn_inference_latency.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
