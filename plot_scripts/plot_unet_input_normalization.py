"""Plot fixed-hyperparameter U-Net results before and after EEG scaling."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def main():
    root = Path(__file__).resolve().parents[1]
    normalized_dir = root / "results_unet_fixed_hparams_normalized_inputs"
    runs = (
        ("Raw EEG input", normalized_dir / "raw_eeg_comparison_metrics.csv", "#66778c"),
        ("Normalized EEG input", normalized_dir / "metrics.csv", "#007c83"),
    )
    models = ["eeg_cnn", "eeg_imu_cnn", "motion_adaptive"]
    labels = ["A · EEG-only", "B · Early fusion", "C · Motion-adaptive"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))
    fig.suptitle("EEG input normalization in residual U-Nets", weight="bold")
    fig.text(.5, .89, "Fixed hyperparameters · kernel 7 · dilation 1 · 5 epochs · 3 seeds",
             ha="center", color="#455061")

    for index, (label, path, color) in enumerate(runs):
        results = pd.read_csv(path).set_index("model").loc[models]
        positions = [i + (index - .5) * .24 for i in range(len(models))]
        for ax, metric, multiplier in zip(axes, ("mse", "cc"), (1e5, 1)):
            ax.errorbar(results[f"{metric}_mean"] * multiplier, positions,
                        xerr=results[f"{metric}_std"] * multiplier,
                        fmt="o", color=color, capsize=4, label=label)
            ax.set_yticks(range(len(models)), labels)
            ax.set_ylim(len(models) - .5, -.5)
            ax.grid(axis="x", alpha=.25)
            ax.spines[["top", "right"]].set_visible(False)
    axes[0].set(xlabel=r"Held-out MSE ($\times10^{-5}$, raw EEG squared)", xscale="log")
    axes[1].set(xlabel="Held-out Pearson correlation")
    handles, legend_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="lower center", ncol=2, frameon=False,
               title="Mean ± 1 SD across seeds")
    fig.tight_layout(rect=(0, .16, 1, .85))
    fig.savefig(normalized_dir / "unet_input_normalization_comparison.png", dpi=200)


if __name__ == "__main__":
    main()
