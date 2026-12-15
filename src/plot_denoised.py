"""Plot held-out trials and the saved models' denoised output.

    python -m src.plot_denoised [--results results] [--seed 0] [--n_test 5]

Needs results/<model>_seed<S>_best.pt from `python -m src.train`.
Writes results/denoised/eeg_N.png (one per held-out trial).
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from .models import MODELS
from .preprocessing import DEFAULT_RAW_DIR, FS, TRIM, load_trial, trial_files, window


@torch.no_grad()
def denoise(model, noisy, imu, size=FS):
    """Run model on non-overlapping 1 s windows and stitch the result."""
    X, M, _ = window(noisy, noisy, imu, size=size, stride=size)
    out = model(torch.from_numpy(X), torch.from_numpy(M)).numpy()[:, 0]
    return out.reshape(-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=DEFAULT_RAW_DIR, type=Path)
    ap.add_argument("--results", default="results")
    ap.add_argument("--seed", type=int, default=0, help="which seed's checkpoints to plot")
    ap.add_argument("--n_test", type=int, default=5)
    ap.add_argument("--zoom", type=float, default=10.0, help="zoom length (s)")
    args = ap.parse_args()

    res = Path(args.results); out_dir = res / "denoised"; out_dir.mkdir(exist_ok=True)
    models = {}
    for name, cls in MODELS.items():
        m = cls(); m.load_state_dict(torch.load(res / f"{name}_seed{args.seed}_best.pt")); m.eval()
        models[name] = m

    for f in trial_files(args.raw)[-args.n_test:]:
        noisy, clean, imu = load_trial(f)
        n = len(noisy) // FS * FS
        noisy, clean, imu = noisy[:n], clean[:n], imu[:, :n]
        preds = {k: denoise(m, noisy, imu) for k, m in models.items()}
        t = np.arange(n) / FS + TRIM  # load_trial already trimmed TRIM s per end

        # zoom on the window where the contaminated channel differs most from clean
        zl = int(args.zoom * FS)
        err = np.convolve((noisy - clean) ** 2, np.ones(zl), "valid")
        z0 = int(err.argmax()); zs = slice(z0, z0 + zl)

        rows = [("Contaminated input (eeg_2)", noisy)] + \
               [(k, p) for k, p in preds.items()]
        fig, axes = plt.subplots(len(rows), 2, figsize=(18, 2.6 * len(rows)),
                                 gridspec_kw={"width_ratios": [2, 1]})
        for i, (title, sig) in enumerate(rows):
            for j, sl in enumerate([slice(None), zs]):
                ax = axes[i, j]
                ax.plot(t[sl], clean[sl], c="k", lw=0.6, alpha=0.6, label="clean (eeg_1)")
                ax.plot(t[sl], sig[sl], c="C3" if i == 0 else f"C{i - 1}", lw=0.6, label=title)
                ax.grid(alpha=0.3)
                if j == 0: ax.set_title(title, loc="left")
                if i == 0 and j == 1: ax.set_title(f"Zoom: {t[z0]:.0f}–{t[z0 + zl - 1]:.0f} s", loc="left")
                if i == len(rows) - 1: ax.set_xlabel("Time (s)")
            mse = np.mean((sig - clean) ** 2); cc = np.corrcoef(sig, clean)[0, 1]
            axes[i, 0].legend(loc="upper right", title=f"MSE {mse:.3f} | cc {cc:.3f}")
        fig.suptitle(f"{f.stem} (held out)")
        fig.tight_layout()
        fig.savefig(out_dir / f"{f.stem}.png", dpi=130); plt.close(fig)
        print("saved", out_dir / f"{f.stem}.png")


if __name__ == "__main__":
    main()
