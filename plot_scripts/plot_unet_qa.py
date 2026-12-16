
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter

# ============================================================
# 1. FILE PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "results_unet_fixed_hparams_normalized_inputs" / "raw_eeg_comparison_metrics.csv"

OUTPUT_DIR = ROOT / "presentation_figures"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

PNG_PATH = OUTPUT_DIR / "unet_qa_comparison.png"
SVG_PATH = OUTPUT_DIR / "unet_qa_comparison.svg"

if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Cannot find U-Net results:\n{DATA_PATH}"
    )

# ============================================================
# 2. LOAD RESULTS
# ============================================================

df = pd.read_csv(DATA_PATH).set_index("model")

models = [
    "eeg_cnn",
    "eeg_imu_cnn",
    "motion_adaptive"
]

labels = [
    "EEG-only U-Net",
    "EEG + IMU U-Net",
    "Motion-Adaptive U-Net"
]

colors = [
    "#4C78A8",
    "#F58518",
    "#54A24B"
]

for model in models + ["no_denoising"]:
    if model not in df.index:
        raise ValueError(
            f"Missing model in metrics.csv: {model}"
        )

data = df.loc[models]

mse_mean = data["mse_mean"].to_numpy(dtype=float)
mse_std = data["mse_std"].to_numpy(dtype=float)

corr_mean = data["cc_mean"].to_numpy(dtype=float)
corr_std = data["cc_std"].to_numpy(dtype=float)

baseline_mse = float(
    df.loc["no_denoising", "mse_mean"]
)

baseline_corr = float(
    df.loc["no_denoising", "cc_mean"]
)

# Scale small MSE values for readability
SCALE = 100000

mse_values = mse_mean * SCALE
mse_errors = mse_std * SCALE

baseline_mse_scaled = baseline_mse * SCALE

# ============================================================
# 3. STYLE
# ============================================================

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 12,
    "axes.titlesize": 18,
    "axes.labelsize": 14,
    "xtick.labelsize": 12,
    "ytick.labelsize": 13,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
    "svg.fonttype": "none",
})

fig, axes = plt.subplots(
    1,
    2,
    figsize=(16, 9),
    facecolor="white"
)

# Main title
fig.suptitle(
    "Supplementary Residual U-Net Comparison",
    fontsize=25,
    fontweight="bold",
    y=0.945
)

# IMPORTANT:
# Reserve separate vertical areas for:
#
# 0.35 - 0.78 : graphs
# 0.27 - 0.31 : x-axis labels
# 0.18        : legend
# 0.09        : footer
#
# This prevents text overlap.

fig.subplots_adjust(
    left=0.17,
    right=0.965,
    top=0.79,
    bottom=0.35,
    wspace=0.46
)

y_positions = np.array([2, 1, 0])

# ============================================================
# 4. LEFT PANEL: TEST MSE
# ============================================================

ax = axes[0]

for i, model in enumerate(models):

    y = y_positions[i]

    ax.errorbar(
        mse_values[i],
        y,
        xerr=mse_errors[i],
        fmt="o",
        color=colors[i],
        ecolor=colors[i],
        markerfacecolor=colors[i],
        markeredgecolor="white",
        markeredgewidth=1.4,
        markersize=12,
        elinewidth=2.2,
        capsize=6,
        capthick=2,
        zorder=4
    )

    # Mean value positioned above each point
    ax.annotate(
        f"{mse_values[i]:.2f}",
        xy=(mse_values[i], y),
        xytext=(0, 20),
        textcoords="offset points",
        ha="center",
        va="bottom",
        fontsize=13,
        fontweight="bold",
        color="#202020"
    )

# No-denoising baseline
ax.axvline(
    baseline_mse_scaled,
    color="#777777",
    linestyle="--",
    linewidth=2,
    zorder=1
)

ax.set_title(
    "Test Reconstruction Error",
    fontsize=19,
    fontweight="medium",
    pad=20,
    loc="center"
)

ax.set_xlabel(
    r"Test MSE ($\times 10^{-5}$; lower is better)",
    fontsize=14,
    labelpad=17
)

ax.set_yticks(y_positions)
ax.set_yticklabels(labels, fontsize=13)

ax.set_ylim(-0.45, 2.5)

# Logarithmic MSE axis
ax.set_xscale("log")
ax.set_xlim(0.8, 60)

ticks = [1, 2, 5, 10, 20, 50]

ax.xaxis.set_major_locator(
    FixedLocator(ticks)
)

ax.xaxis.set_major_formatter(
    FuncFormatter(lambda x, pos: f"{x:g}")
)

ax.minorticks_off()

ax.grid(
    axis="x",
    color="#DDE2E8",
    linewidth=0.8,
    alpha=0.85
)

ax.set_axisbelow(True)

# ============================================================
# 5. RIGHT PANEL: CORRELATION
# ============================================================

ax2 = axes[1]

for i, model in enumerate(models):

    y = y_positions[i]

    ax2.errorbar(
        corr_mean[i],
        y,
        xerr=corr_std[i],
        fmt="o",
        color=colors[i],
        ecolor=colors[i],
        markerfacecolor=colors[i],
        markeredgecolor="white",
        markeredgewidth=1.4,
        markersize=12,
        elinewidth=2.2,
        capsize=6,
        capthick=2,
        zorder=4
    )

    ax2.annotate(
        f"{corr_mean[i]:.3f}",
        xy=(corr_mean[i], y),
        xytext=(0, 20),
        textcoords="offset points",
        ha="center",
        va="bottom",
        fontsize=13,
        fontweight="bold",
        color="#202020"
    )

ax2.axvline(
    baseline_corr,
    color="#777777",
    linestyle="--",
    linewidth=2,
    zorder=1
)

ax2.set_title(
    "Waveform Similarity",
    fontsize=19,
    fontweight="medium",
    pad=20,
    loc="center"
)

ax2.set_xlabel(
    "Pearson correlation (higher is better)",
    fontsize=14,
    labelpad=17
)

ax2.set_yticks(y_positions)
ax2.set_yticklabels(labels, fontsize=13)

ax2.set_xlim(0.45, 0.85)
ax2.set_ylim(-0.45, 2.5)

ax2.grid(
    axis="x",
    color="#DDE2E8",
    linewidth=0.8,
    alpha=0.85
)

ax2.set_axisbelow(True)

# ============================================================
# 6. CLEAN AXES
# ============================================================

for axis in axes:

    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)

    axis.spines["left"].set_color("#999999")
    axis.spines["bottom"].set_color("#999999")

    axis.tick_params(
        axis="both",
        which="major",
        length=4,
        color="#777777"
    )

# ============================================================
# 7. SHARED LEGEND
# ============================================================

legend_handles = [
    Line2D(
        [0], [0],
        marker="o",
        color="#444444",
        linewidth=2,
        markersize=8,
        label="Mean ± 1 SD (3 seeds)"
    ),
    Line2D(
        [0], [0],
        color="#777777",
        linestyle="--",
        linewidth=2,
        label="No denoising (raw EEG)"
    )
]

fig.legend(
    handles=legend_handles,
    loc="center",
    bbox_to_anchor=(0.5, 0.195),
    ncol=2,
    frameon=False,
    fontsize=13,
    handlelength=2.5,
    columnspacing=3.0
)

# ============================================================
# 8. FOOTER
# ============================================================

fig.text(
    0.5,
    0.105,
    "Held-out test trials | 3 seeds | "
    "5 epochs | Fixed hyperparameters (kernel 7, dilation 1)",
    ha="center",
    va="center",
    fontsize=12,
    color="#555555"
)

fig.text(
    0.5,
    0.065,
    "MSE axis uses a logarithmic scale | "
    "Best checkpoints selected using validation MSE",
    ha="center",
    va="center",
    fontsize=11,
    color="#777777"
)

# ============================================================
# 9. SAVE FILES
# ============================================================

fig.savefig(
    PNG_PATH,
    dpi=300,
    facecolor="white"
)

fig.savefig(
    SVG_PATH,
    facecolor="white"
)

print("Loaded U-Net results from:", DATA_PATH)

print("\nSaved files:")
print("PNG:", PNG_PATH)
print("SVG:", SVG_PATH)

plt.show()
