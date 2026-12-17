"""Draw the three residual U-Nets used in the fixed-hyperparameter experiment."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch


OUTPUT = Path(__file__).resolve().parents[1] / "final_report" / "figures"
LEVELS = (47, 34, 21)
ENCODER = "#165980"
MOTION = "#94541e"
FUSION = "#6b4787"
DECODER = "#246757"
INK = "#182833"


def box(ax, x, y, width, title, detail, color):
    ax.add_patch(FancyBboxPatch(
        (x - width / 2, y - 3.6), width, 7.2,
        boxstyle="round,pad=0.12,rounding_size=0.9",
        facecolor=color + "12", edgecolor=color, linewidth=1.1,
    ))
    ax.text(x, y + 1.15, title, ha="center", va="center",
            fontsize=9.1, color=INK, weight="semibold")
    ax.text(x, y - 1.55, detail, ha="center", va="center",
            fontsize=8, color=INK)


def edge(ax, start, end, label="", dashed=False):
    ax.annotate("", xy=end, xytext=start, arrowprops={
        "arrowstyle": "-|>", "color": "#536575", "lw": 1.05,
        "linestyle": "--" if dashed else "-", "mutation_scale": 10,
        "shrinkA": 1, "shrinkB": 1,
    })
    if label:
        x = (start[0] + end[0]) / 2
        y = (start[1] + end[1]) / 2
        ax.text(x + 1 if start[0] == end[0] else x,
                y if start[0] == end[0] else y + 1,
                label, ha="left" if start[0] == end[0] else "center",
                va="bottom", fontsize=7.5, color="#43586a")


def encoder(ax, x, width, widths, color):
    for index, (y, channels, length) in enumerate(zip(LEVELS, widths, (256, 128, 64))):
        box(ax, x, y, width, f"Encoder level {index + 1}",
            f"{channels} × {length}", color)
        if index:
            edge(ax, (x, LEVELS[index - 1] - 3.6), (x, y + 3.6), "stride 2")


def decoder(ax, x, width):
    for y, channels, length in zip(LEVELS[:2], (16, 32), (256, 128)):
        box(ax, x, y, width, "Concat skip + block", f"{channels} × {length}", DECODER)
    edge(ax, (x, LEVELS[1] + 3.6), (x, LEVELS[0] - 3.6), "upsample ×2")
    box(ax, x, 60, width, "Residual output", r"$\hat{y}=s(x_n-\hat{a})$", DECODER)
    edge(ax, (x, LEVELS[0] + 3.6), (x, 56.4), "1 × 1 artifact head")
    ax.text(x, 15, "Linear upsampling", ha="center", fontsize=8, color=DECODER)


def early_path(ax, use_imu):
    x, width, dx, dw = 18, 30, 78, 33
    if use_imu:
        box(ax, x, 60, width, "Concatenate inputs",
            "Normalized EEG + IMU  ·  7 × 256", ENCODER)
    else:
        box(ax, x, 60, width, "Normalized EEG", "1 × 256", ENCODER)
    edge(ax, (x, 56.4), (x, 50.6))
    encoder(ax, x, width, (16, 32, 64), ENCODER)
    decoder(ax, dx, dw)
    for y in LEVELS[:2]:
        edge(ax, (x + width / 2, y), (dx - dw / 2, y), "skip", dashed=True)
    edge(ax, (x + width / 2, 21), (dx, 21), "bottleneck")
    edge(ax, (dx, 21), (dx, 30.4), "upsample ×2")


def motion_adaptive_path(ax):
    eeg, imu, fusion, dec = 11, 34, 60, 87
    width, fw, dw = 18, 20, 21
    box(ax, eeg, 60, width, "Normalized EEG", "1 × 256", ENCODER)
    box(ax, imu, 60, width, "Standardized IMU", "6 × 256", MOTION)
    for x in (eeg, imu):
        edge(ax, (x, 56.4), (x, 50.6))
    encoder(ax, eeg, width, (16, 32, 64), ENCODER)
    encoder(ax, imu, width, (8, 16, 32), MOTION)
    decoder(ax, dec, dw)
    for y, channels, length in zip(LEVELS, (16, 32, 64), (256, 128, 64)):
        box(ax, fusion, y, fw, "Gated fusion", f"{channels} × {length}", FUSION)
        edge(ax, (imu + width / 2, y), (fusion - fw / 2, y))
        # Route the EEG feature above the IMU block at each level.
        ax.plot([eeg + width / 2, eeg + width / 2 + 1, fusion, fusion],
                [y + 2, y + 4.5, y + 4.5, y + 3.8],
                color="#536575", linewidth=1.0)
        edge(ax, (fusion, y + 4.5), (fusion, y + 3.6))
        if y != LEVELS[-1]:
            edge(ax, (fusion + fw / 2, y), (dec - dw / 2, y), "skip", dashed=True)
    edge(ax, (fusion + fw / 2, 21), (dec, 21))
    edge(ax, (dec, 21), (dec, 30.4), "upsample ×2")
    ax.text(2, 14, r"Per level: $F=\mathrm{Conv}_{1\times1}([\alpha E,\ I\odot\sigma(\mathrm{Conv}_{7}(I))])$",
            fontsize=8, color=FUSION)


def draw(name, title, params, render):
    fig, ax = plt.subplots(figsize=(9, 5.25))
    fig.subplots_adjust(left=.03, right=.98, bottom=.035, top=.99)
    ax.set(xlim=(0, 100), ylim=(0, 75))
    ax.axis("off")
    ax.text(2, 72, title, fontsize=16, weight="bold", color=INK, va="top")
    ax.text(2, 67.3, f"{params:,} trainable parameters  ·  Tensors shown as channels × samples",
            fontsize=8.5, color="#43586a")
    render(ax)
    ax.text(2, 8.2, "Each block: 2 × (Conv1d, kernel 7 → BatchNorm1d → ReLU). "
            "Encoder downsampling uses stride-2 Conv1d.",
            fontsize=8.1, color=INK)
    ax.text(2, 4.5, r"$x_n=x/s$ and $s$ is the noisy training EEG standard deviation. "
            r"$\hat{a}$ is the artifact in normalized units.",
            fontsize=8.1, color=INK)
    fig.savefig(OUTPUT / f"{name}.pdf", metadata={"Title": title})
    fig.savefig(OUTPUT / f"{name}.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    OUTPUT.mkdir(parents=True, exist_ok=True)
    draw("unet_model_a_eeg_only", "Model A · EEG-only residual U-Net",
         128417, lambda ax: early_path(ax, use_imu=False))
    draw("unet_model_b_early_fusion", "Model B · Early-fusion residual U-Net",
         129089, lambda ax: early_path(ax, use_imu=True))
    draw("unet_model_c_motion_adaptive", "Model C · Motion-adaptive residual U-Net",
         169626, motion_adaptive_path)
