from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

# ============================================================
# Data from report table (historical lightweight CNN results)
# ============================================================

models = ["EEG-only", "EEG + IMU", "Motion-Adaptive"]

# Table 1 values from your report
test_mse_mean = np.array([0.002256, 0.002875, 0.002521])
test_mse_std  = np.array([0.000120, 0.000149, 0.000089])

corr_mean = np.array([0.7619, 0.7360, 0.7496])
corr_std  = np.array([0.0022, 0.0098, 0.0004])

params = [14881, 16225, 37825]

# No-denoising baseline from report
baseline_mse = 0.017190
baseline_corr = 0.739

# MSE reduction relative to noisy EEG baseline
mse_reduction = (baseline_mse - test_mse_mean) / baseline_mse * 100.0

# Propagate std to percentage scale
mse_reduction_std = (test_mse_std / baseline_mse) * 100.0

# Colors
colors = ["#4C78A8", "#F58518", "#54A24B"]

# ============================================================
# Figure setup
# ============================================================

fig, axes = plt.subplots(1, 2, figsize=(14, 6.6))
fig.patch.set_facecolor("white")

# reverse y positions so EEG-only is at top
y = np.arange(len(models))[::-1]

# ============================================================
# Left plot: Reconstruction error reduction
# ============================================================

ax = axes[0]
bars = ax.barh(
    y,
    mse_reduction,
    xerr=mse_reduction_std,
    color=colors,
    edgecolor="none",
    height=0.55,
    error_kw=dict(ecolor="black", lw=1.4, capsize=5, capthick=1.4, zorder=3),
    zorder=2
)

ax.set_yticks(y)
ax.set_yticklabels(models, fontsize=14)
ax.set_xlim(0, 100)
ax.set_xlabel("MSE reduction relative to noisy EEG (%)", fontsize=14)
ax.set_title("Reconstruction Error Reduction", fontsize=20, pad=20, loc="center")

# grid
ax.xaxis.grid(True, alpha=0.22, zorder=0)
ax.set_axisbelow(True)

# label bars: value + params
for i, bar in enumerate(bars):
    width = bar.get_width()
    yc = bar.get_y() + bar.get_height() / 2

    # main percentage label outside right
    ax.text(
        width + 1.8,
        yc,
        f"{mse_reduction[i]:.1f}%",
        va="center",
        ha="left",
        fontsize=16,
        fontweight="bold",
        color="black"
    )

    # parameter count inside the bar, white text
    ax.text(
        1.0,
        yc - 0.18,
        f"{params[i]:,} params",
        va="center",
        ha="left",
        fontsize=13,
        color="white",
        alpha=0.98
    )

# ============================================================
# Right plot: Waveform similarity
# ============================================================

ax2 = axes[1]
bars2 = ax2.barh(
    y,
    corr_mean,
    xerr=corr_std,
    color=colors,
    edgecolor="none",
    height=0.55,
    error_kw=dict(ecolor="black", lw=1.4, capsize=5, capthick=1.4, zorder=3),
    zorder=2
)

ax2.set_yticks(y)
ax2.set_yticklabels(models, fontsize=14)
ax2.set_xlim(0.70, 0.78)
ax2.set_xlabel("Pearson correlation with reference EEG", fontsize=14)
ax2.set_title("Waveform Similarity", fontsize=20, pad=20, loc="center")

# baseline line
ax2.axvline(
    baseline_corr,
    color="dimgray",
    linestyle="--",
    linewidth=2,
    alpha=0.8,
    zorder=1
)

# baseline text
ax2.text(
    baseline_corr + 0.001,
    -0.32,
    f"No denoising baseline: {baseline_corr:.3f}",
    fontsize=11.5,
    color="dimgray",
    ha="left",
    va="center"
)

# grid
ax2.xaxis.grid(True, alpha=0.22, zorder=0)
ax2.set_axisbelow(True)

# correlation labels, pushed to the right of error bars
for i, bar in enumerate(bars2):
    width = bar.get_width()
    yc = bar.get_y() + bar.get_height() / 2

    # place label to the right of the bar/errorbar so it won't overlap
    label_x = min(width + corr_std[i] + 0.0018, 0.777)

    ax2.text(
        label_x,
        yc,
        f"{corr_mean[i]:.3f}",
        va="center",
        ha="left",
        fontsize=16,
        fontweight="bold",
        color="black",
        zorder=5
    )

# ============================================================
# Global title + footer
# ============================================================

fig.suptitle(
    "Lightweight CNN EEG Denoising",
    fontsize=28,
    fontweight="bold",
    y=0.98
)

fig.text(
    0.5,
    0.04,
    "Historical multi-seed experiment | Held-out test trials | 3 seeds | Error bars = ±1 SD across seeds",
    ha="center",
    fontsize=14,
    color="dimgray"
)

# clean spines
for a in axes:
    a.spines["top"].set_visible(False)
    a.spines["right"].set_visible(False)
    a.tick_params(axis="x", labelsize=13)
    a.tick_params(axis="y", labelsize=16)

# layout
plt.tight_layout(rect=[0, 0.09, 1, 0.94])

# ============================================================
# Save figure
# ============================================================

ROOT = Path(__file__).resolve().parents[1]
output_dir = ROOT / "presentation_figures"
output_dir.mkdir(parents=True, exist_ok=True)

png_path = output_dir / "cnn_main_results_improved.png"
svg_path = output_dir / "cnn_main_results_improved.svg"

plt.savefig(png_path, dpi=300, bbox_inches="tight")
plt.savefig(svg_path, bbox_inches="tight")

print(f"PNG saved to: {png_path}")
print(f"SVG saved to: {svg_path}")

plt.show()