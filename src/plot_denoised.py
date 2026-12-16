"""Plot held-out trials and the saved models' denoised output.

    python -m src.plot_denoised [--results results] [--seed 0] [--n_test 5]

Needs results/<model>_seed<S>_best.pt or results/<model>_best.pt from `python -m src.train`.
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


def load_checkpoint(path, name):
    cls = MODELS[name]
    checkpoint = torch.load(path, map_location="cpu")
    if "state_dict" in checkpoint:
        model = cls(**checkpoint["model_kwargs"])
        state = checkpoint["state_dict"]
        normalize = checkpoint["normalize"]
    else:
        model = cls(batch_norm=False)
        state = checkpoint
        if name == "motion_adaptive":
            state.setdefault("eeg_coefficient", model.eeg_coefficient.detach())
        normalize = True
    model.load_state_dict(state)
    return model.eval(), normalize


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=DEFAULT_RAW_DIR, type=Path)
    ap.add_argument("--results", default="results")
    ap.add_argument("--seed", type=int, default=0, help="which seed?s checkpoints to plot")
    ap.add_argument("--n_test", type=int, default=5)
    ap.add_argument("--zoom", type=float, default=10.0, help="zoom length (s)")
    ap.add_argument("--ylim", type=float, default=None,
                    help="symmetric y-limit for every panel (default: largest |input| or "
                         "|clean| value over all plotted trials)")
    args = ap.parse_args()

    res = Path(args.results); out_dir = res / "denoised"; out_dir.mkdir(exist_ok=True)
    models = {}
    for name in MODELS:
        checkpoint_path = res / f"{name}_seed{args.seed}_best.pt"
        if args.seed == 0 and not checkpoint_path.is_file():
            checkpoint_path = res / f"{name}_best.pt"
        if not checkpoint_path.is_file():
            continue
        models[name] = load_checkpoint(checkpoint_path, name)
    if not models:
        ap.error(f"No model checkpoints found in {res}")

    files = trial_files(args.raw)[-args.n_test:]
    display_normalized = all(normalize for _, normalize in models.values())
    ylim = args.ylim
    if ylim is None:  # one common scale for all panels of all trials
        peaks = []
        for f in files:
            noisy, clean, _ = load_trial(f, normalize=display_normalized)
            peaks.append(max(np.abs(noisy).max(), np.abs(clean).max()))
        ylim = 1.05 * max(peaks)
    print(f"y-limits: +/-{ylim:.3g} for all panels")

    for f in files:
        inputs = {normalize: load_trial(f, normalize=normalize)
                  for normalize in {normalize for _, normalize in models.values()}}
        noisy, clean, _ = inputs[display_normalized]
        n = len(noisy) // FS * FS
        noisy, clean = noisy[:n], clean[:n]
        preds = {}
        for name, (model, normalize) in models.items():
            model_noisy, model_clean, imu = inputs[normalize]
            pred = denoise(model, model_noisy[:n], imu[:, :n])
            if normalize != display_normalized:
                scale = np.linalg.norm(clean) / np.linalg.norm(model_clean[:n])
                pred = pred * scale
            preds[name] = pred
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
                ax.set_ylim(-ylim, ylim)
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
