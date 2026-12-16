
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter

# ============================================================
# 1. FILE PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "results_multiseed" / "metrics_per_seed.csv"
SUMMARY_PATH = ROOT / "results_multiseed" / "metrics.csv"

OUTPUT_DIR = ROOT / "presentation_figures"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

PNG_PATH = OUTPUT_DIR / "cnn_seed_stability.png"
SVG_PATH = OUTPUT_DIR / "cnn_seed_stability.svg"

# ============================================================
# 2. LOAD ACTUAL EXPERIMENT DATA
# ============================================================

df = pd.read_csv(DATA_PATH)
summary = pd.read_csv(SUMMARY_PATH)

models = [
    "eeg_cnn",
    "eeg_imu_cnn",
    "motion_adaptive",
]

labels = [
    "EEG-only",
    "EEG + IMU",
    "Motion-Adaptive",
]

colors = [
    "#4C78A8",
    "#F58518",
    "#54A24B",
]

baseline_corr = float(
    summary.loc[
        summary["model"] == "no_denoising",
        "cc_mean"
    ].iloc[0]
)

# ============================================================
# 3. FIGURE STYLING
# ============================================================

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 12,
    "axes.titlesize": 17,
    "axes.labelsize": 13,
    "xtick.labelsize": 11,
    "ytick.labelsize": 13,
    "svg.fonttype": "none",
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
})

fig, axes = plt.subplots(
    1,
    2,
    figsize=(15, 6.8)
)

fig.suptitle(
    "Seed-Level Stability of Lightweight CNNs",
    fontsize=23,
    fontweight="bold",
    y=0.95
)

# Leave dedicated space for:
# - Main title
# - Plot labels
# - Legend
# - Footer
fig.subplots_adjust(
    left=0.12,
    right=0.96,
    top=0.78,
    bottom=0.30,
    wspace=0.43
)

y_positions = np.array([2, 1, 0])

# Small offsets make the three seed dots visible.
seed_offsets = {
    0: -0.10,
    1: 0.00,
    2: 0.10,
}

# ============================================================
# 4. HELPER FUNCTION FOR INDIVIDUAL SEEDS
# ============================================================

def plot_seed_results(ax, metric, is_mse):

    all_values = []

    for i, model in enumerate(models):

        model_data = (
            df[df["model"] == model]
            .sort_values("seed")
        )

        values = model_data[metric].to_numpy(dtype=float)
        seeds = model_data["seed"].to_numpy(dtype=int)

        mean = values.mean()
        std = values.std(ddof=1)

        y = y_positions[i]
        color = colors[i]

        all_values.extend(values)

        # Individual seed dots
        for seed, value in zip(seeds, values):

            offset = seed_offsets.get(int(seed), 0)

            ax.scatter(
                value,
                y + offset,
                s=80,
                color=color,
                edgecolors="white",
                linewidths=1.4,
                alpha=0.95,
                zorder=4
            )

        # Mean +/- 1 standard deviation
        ax.errorbar(
            mean,
            y,
            xerr=std,
            fmt="D",
            color="#202020",
            markerfacecolor="#202020",
            markersize=7,
            capsize=5,
            capthick=1.5,
            elinewidth=1.7,
            zorder=5
        )

        # Place value label ABOVE the data row.
        # This avoids overlapping error bars.
        text_value = (
            f"{mean:.6f}"
            if is_mse
            else f"{mean:.3f}"
        )

        ax.annotate(
            text_value,
            xy=(mean, y),
            xytext=(0, 20),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold",
            color="#202020",
            zorder=6
        )

    # Common formatting
    ax.set_yticks(y_positions)
    ax.set_yticklabels(labels)

    ax.set_ylim(-0.45, 2.55)

    ax.grid(
        axis="x",
        color="#DDE2E8",
        linewidth=0.8,
        alpha=0.8
    )

    ax.set_axisbelow(True)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.spines["left"].set_color("#777777")
    ax.spines["bottom"].set_color("#777777")

    return np.array(all_values)


# ============================================================
# 5. LEFT PANEL: TEST MSE
# ============================================================

ax = axes[0]

mse_values = plot_seed_results(
    ax,
    metric="mse",
    is_mse=True
)

ax.set_title(
    "Test MSE Across Seeds",
    loc="center",
    pad=15
)

ax.set_xlabel(
    "Test MSE (lower is better)",
    labelpad=10
)

# Enough space for all dots and error bars.
ax.set_xlim(0.00185, 0.00325)

ax.xaxis.set_major_formatter(
    FormatStrFormatter("%.4f")
)

# ============================================================
# 6. RIGHT PANEL: PEARSON CORRELATION
# ============================================================

ax = axes[1]

corr_values = plot_seed_results(
    ax,
    metric="cc",
    is_mse=False
)

ax.set_title(
    "Correlation Across Seeds",
    loc="center",
    pad=15
)

ax.set_xlabel(
    "Pearson correlation with reference EEG",
    labelpad=10
)

ax.set_xlim(0.705, 0.780)

ax.xaxis.set_major_formatter(
    FormatStrFormatter("%.2f")
)

# No-denoising baseline
ax.axvline(
    baseline_corr,
    color="#777777",
    linestyle="--",
    linewidth=2,
    zorder=2
)

# Keep the baseline explanation in the legend,
# not inside the plot or near its x-axis.

# ============================================================
# 7. LEGEND
# ============================================================

legend_items = [
    Line2D(
        [0], [0],
        marker="o",
        linestyle="None",
        color="#777777",
        markerfacecolor="#777777",
        markersize=8,
        label="Individual seed"
    ),
    Line2D(
        [0], [0],
        marker="D",
        color="#202020",
        markersize=7,
        linewidth=1.6,
        label="Mean +/- 1 SD"
    ),
    Line2D(
        [0], [0],
        color="#777777",
        linestyle="--",
        linewidth=2,
        label=f"No denoising (r = {baseline_corr:.3f})"
    ),
]

fig.legend(
    handles=legend_items,
    loc="lower center",
    bbox_to_anchor=(0.5, 0.15),
    ncol=3,
    frameon=False,
    fontsize=11,
    columnspacing=2.5,
    handlelength=2.0
)

# ============================================================
# 8. FOOTER
# ============================================================

fig.text(
    0.5,
    0.075,
    "Historical normalized CNN experiment | "
    "3 random seeds (0, 1, 2) | "
    "Held-out test trials",
    ha="center",
    va="center",
    fontsize=11,
    color="#666666"
)

# ============================================================
# 9. SAVE RESULTS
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

print("Saved PNG:", PNG_PATH)
print("Saved SVG:", SVG_PATH)

plt.show()
