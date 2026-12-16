"""Presentation figure: noisy EEG y(t) = clean EEG s(t) + motion noise n(t).

    python -m src.plot_problem                      # Trial 19, auto-picked burst
    python -m src.plot_problem --trial 21 --start 120 --length 8

s = eeg_1 (clean reference), y = eeg_2 (motion-contaminated), n = y - s.
Signals are the normalised, 256 Hz versions used for training (units of the
clean channel's std). Writes figures/problem_overview.{png,svg}.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .preprocessing import DEFAULT_RAW_DIR, FS, load_trial, trial_files

CLEAN, NOISE, NOISY, INK = "#1b7f79", "#d1495b", "#2b2d42", "#444444"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=DEFAULT_RAW_DIR, type=Path)
    ap.add_argument("--trial", type=int, default=19, help="trial number (1-23)")
    ap.add_argument("--start", type=float, default=None,
                    help="segment start in s (default: auto, the strongest burst)")
    ap.add_argument("--length", type=float, default=10.0, help="segment length (s)")
    ap.add_argument("--out", default="figures/problem_overview")
    ap.add_argument("--transparent", action="store_true", help="transparent background")
    args = ap.parse_args()

    f = next(p for p in trial_files(args.raw) if p.stem == f"eeg_{args.trial}")
    y, s, _ = load_trial(f)
    n = y - s
    L = int(args.length * FS)
    if args.start is None:  # window with the most motion-noise energy
        i0 = int(np.convolve(n ** 2, np.ones(L), "valid").argmax())
    else:
        i0 = int(args.start * FS)
    sl = slice(i0, i0 + L)
    t = np.arange(L) / FS
    s, n, y = s[sl], n[sl], y[sl]
    lim = 1.08 * max(np.abs(y).max(), np.abs(n).max(), np.abs(s).max())

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 16})
    fig, axes = plt.subplots(3, 1, figsize=(12, 7.2), sharex=True, sharey=True)
    rows = [(s, CLEAN, "Clean EEG", "s(t)"),
            (n, NOISE, "Motion noise", "n(t)"),
            (y, NOISY, "Noisy EEG", "y(t)")]
    for ax, (sig, c, name, sym) in zip(axes, rows):
        ax.plot(t, sig, color=c, lw=1.3)
        ax.set_ylim(-lim, lim); ax.set_xlim(0, args.length)
        ax.set_yticks([]); ax.axhline(0, color="#cccccc", lw=0.8, zorder=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.text(-0.015, 0.5, sym, transform=ax.transAxes, ha="right", va="center",
                fontsize=26, color=c, fontweight="bold")
        ax.text(0.006, 0.93, name, transform=ax.transAxes, ha="left", va="top",
                fontsize=15, color=c)
        if ax is not axes[-1]:
            ax.tick_params(bottom=False)
    axes[-1].set_xlabel("Time (s)", color=INK)
    axes[-1].tick_params(colors=INK)
    axes[-1].spines["bottom"].set_color(INK)
    for ax in axes[:-1]:
        ax.spines["bottom"].set_visible(False)

    fig.subplots_adjust(left=0.1, right=0.98, top=0.97, bottom=0.15, hspace=0.32)
    # "+" between s and n, "=" between n and y, centred in the left margin
    for upper, lower, sym in [(axes[0], axes[1], "+"), (axes[1], axes[2], "=")]:
        yc = (upper.get_position().y0 + lower.get_position().y1) / 2
        fig.text(0.05, yc, sym, ha="center", va="center", fontsize=40,
                 color=INK, fontweight="bold")
    fig.text(0.1, 0.012, "Same amplitude scale on all three traces (units of the clean "
             "channel's std)", fontsize=11, color="#777777", ha="left", va="bottom")

    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "svg"):
        fig.savefig(out.with_suffix(f".{ext}"), dpi=300, transparent=args.transparent)
    print(f"{f.stem}: {t[0] + i0 / FS:.1f}-{t[-1] + i0 / FS:.1f} s -> {out}.png / .svg")


if __name__ == "__main__":
    main()
