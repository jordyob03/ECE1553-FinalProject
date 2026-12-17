"""Score saved U-Nets relative to trial reference power and time CPU inference."""
import csv
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
from torch.utils.data import DataLoader, TensorDataset

from .models import MODELS
from .preprocessing import DEFAULT_RAW_DIR, load_trial, trial_files, window


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    root = Path("results_unet_fixed_hparams_normalized_inputs")
    trials = []
    for path in trial_files(DEFAULT_RAW_DIR)[-5:]:
        eeg, reference, imu = load_trial(path, normalize=False)
        scale = float(reference.astype("float64").std()) + 1e-8
        tensors = tuple(torch.from_numpy(x) for x in window(eeg, reference, imu))
        trials.append((DataLoader(TensorDataset(*tensors), batch_size=128), scale))

    rows = []
    for name, cls in [("no_denoising", None), *MODELS.items()]:
        for seed in range(3 if cls else 1):
            if cls:
                checkpoint = torch.load(root / f"{name}_seed{seed}_best.pt",
                                        map_location="cpu", weights_only=True)
                model = cls(**checkpoint["model_kwargs"]).eval()
                model.load_state_dict(checkpoint["state_dict"])
                x, m, _ = next(iter(trials[0][0]))
                inputs = x[:1], m[:1]
                for _ in range(50):
                    model(*inputs)
                elapsed = []
                for _ in range(300):
                    start = perf_counter()
                    model(*inputs)
                    elapsed.append((perf_counter() - start) * 1e3)
                latency = median(elapsed)
            else:
                latency = None

            total, count = 0.0, 0
            for batches, scale in trials:
                for x, m, y in batches:
                    prediction = model(x, m) if cls else x
                    total += ((prediction - y) / scale).square().sum().item()
                    count += y.numel()
            row = dict(model=name, seed=seed if cls else None,
                       reference_power_mse=total / count, median_batch1_cpu_ms=latency)
            rows.append(row)
            print(row, flush=True)

    with (root / "reference_power_metrics_and_cpu_latency.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
