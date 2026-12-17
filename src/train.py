"""Train and compare the three models over several seeds:  python -m src.train

Trials are split into train / validation / test. For every (model, seed) the
best epoch is chosen on the validation trials; the test trials are scored once,
with that checkpoint, after training. Results are reported as mean +/- std
over seeds.

Outputs (in results/):
  <model>_seed<S>_best.pt   best-validation checkpoint for every model and seed
  metrics.csv / .json       mean and std over seeds (test MSE / correlation)
  metrics_per_seed.csv      one row per (model, seed)
  history.json              per-epoch train loss and validation metrics
  training_curves.png       validation curves, mean +/- std over seeds
  metrics_comparison.png    test metrics, mean with std error bars
"""
import argparse
from copy import deepcopy
from itertools import islice, product
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

from .dataset import build_datasets
from .evaluate import baseline, evaluate
from .models import MODELS
from .preprocessing import DEFAULT_RAW_DIR


def plot_curves(history, base, out):
    """history[model][seed] = per-epoch lists; base = no-denoising on validation."""
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.5))
    for i, (name, runs) in enumerate(history.items()):
        for a, key in zip(ax, ["train_loss", "val_mse", "val_cc"]):
            arr = np.array([r[key] for r in runs.values()])  # seeds x epochs
            ep = np.arange(1, arr.shape[1] + 1)
            m, s = arr.mean(0), arr.std(0)
            a.plot(ep, m, c=f"C{i}", label=name)
            a.fill_between(ep, m - s, m + s, color=f"C{i}", alpha=0.2)
    ax[1].axhline(base["mse"], ls="--", c="gray", label="no denoising")
    ax[2].axhline(base["cc"], ls="--", c="gray", label="no denoising")
    for a, t in zip(ax, ["Train loss (MSE)", "Validation MSE", "Validation correlation"]):
        a.set(title=t + " (mean ± std over seeds)", xlabel="Epoch")
        a.grid(alpha=0.3); a.legend()
    ax[0].set_yscale("log")
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)


def plot_metrics(df, out):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    for a, col, t in zip(ax, ["mse", "cc"], ["Test MSE (lower is better)",
                                              "Test correlation (higher is better)"]):
        mean, std = df[f"{col}_mean"], df[f"{col}_std"].fillna(0)
        a.bar(df.index, mean, yerr=std, capsize=4,
              color=["gray"] + [f"C{i}" for i in range(len(df) - 1)])
        a.set_title(t); a.tick_params(axis="x", rotation=20); a.grid(alpha=0.3, axis="y")
        for i, v in enumerate(mean):
            a.text(i, v, f"{v:.3g}", ha="center", va="bottom")
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)


def summarize(rows, history, base, base_val, out, n_seeds):
    """Write metrics tables/plots (mean ± std over seeds) and print a summary."""
    out = Path(out)
    per_seed = pd.DataFrame(rows)
    per_seed.to_csv(out / "metrics_per_seed.csv", index=False)
    agg = per_seed.groupby("model", sort=False).agg(
        mse_mean=("mse", "mean"), mse_std=("mse", "std"),
        cc_mean=("cc", "mean"), cc_std=("cc", "std"),
        val_mse_mean=("val_mse", "mean"), best_epoch_mean=("best_epoch", "mean"),
        params=("params", "first"))
    agg.loc["no_denoising"] = [base["mse"], 0.0, base["cc"], 0.0, np.nan, np.nan, np.nan]
    agg = agg.loc[["no_denoising", *history]]
    agg.to_csv(out / "metrics.csv")
    (out / "metrics.json").write_text(agg.to_json(orient="index", indent=2))
    (out / "history.json").write_text(json.dumps(history, indent=2))
    plot_curves(history, base_val, out / "training_curves.png")
    plot_metrics(agg, out / "metrics_comparison.png")
    print(f"\nTest metrics, mean ± std over {n_seeds} seeds:")
    for name, r in agg.iterrows():
        print(f"  {name:16s} mse {r.mse_mean:.4f} ± {r.mse_std:.4f}   "
              f"cc {r.cc_mean:.3f} ± {r.cc_std:.3f}   best epoch {r.best_epoch_mean:.1f}")
    print(f"\nSaved metrics and plots to {out}/")



def fit(cls, config, data, device, epochs, lr, seed, label, max_batches=None):
    torch.manual_seed(seed)
    model = cls(**config).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loader = DataLoader(data["train"], batch_size=64, shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    history = {"train_loss": [], "val_mse": [], "val_cc": []}
    best_mse, best_epoch, best_state = float("inf"), None, None
    for epoch in range(1, epochs + 1):
        model.train()
        total = torch.zeros((), device=device)
        seen = 0
        for x, m, y in islice(loader, max_batches):
            x, m, y = x.to(device), m.to(device), y.to(device)
            opt.zero_grad()
            loss = torch.nn.functional.mse_loss(model(x, m), y)
            loss.backward()
            opt.step()
            total += loss.detach() * len(x)
            seen += len(x)
        train_loss = total.item() / seen
        val = evaluate(model, data["val"], device)
        history["train_loss"].append(train_loss)
        history["val_mse"].append(val["mse"])
        history["val_cc"].append(val["cc"])
        if val["mse"] < best_mse:
            best_mse, best_epoch = val["mse"], epoch
            best_state = deepcopy(model.state_dict())
        print(f"{label} epoch {epoch}/{epochs} train={train_loss:.6g} "
              f"val_mse={val['mse']:.6g} val_cc={val['cc']:.4f}", flush=True)
    if best_state is None:
        raise RuntimeError(f"No finite validation MSE for {label}")
    model.load_state_dict(best_state)
    return model, history, best_mse, best_epoch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=DEFAULT_RAW_DIR, type=Path)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--out", default="results")
    ap.add_argument("--kernel-sizes", nargs="+", type=int, default=[7],
                    help="kernel sizes to search (several values = grid search)")
    ap.add_argument("--strides", nargs="+", type=int, default=[1],
                    help="strides to search (CNN only; U-Net needs 1)")
    ap.add_argument("--dilations", nargs="+", type=int, default=[1],
                    help="dilations to search (several values = grid search)")
    ap.add_argument("--n_val", "--val-trials", dest="val_trials", type=int, default=3)
    ap.add_argument("--n_test", type=int, default=5)
    ap.add_argument("--model", choices=MODELS, help="Train only the selected model")
    ap.add_argument("--architecture", choices=("unet", "cnn"), default="cnn",
                    help="Architecture for Models B and C (default: plain CNN; "
                         "'unet' = residual U-Net)")
    ap.add_argument("--eeg-unet", action="store_true",
                    help="Use an EEG-only residual U-Net for Model A")
    ap.add_argument("--raw-eeg", action="store_true",
                    help="Leave EEG in raw units (default: standardise by the clean channel's std)")
    ap.add_argument("--eeg-gate", action="store_true",
                    help="Enable the optional EEG feature gate in MotionAdaptiveCNN")
    ap.add_argument("--normalize-unet-input", action="store_true",
                    help="Train residual U-Nets with a fixed EEG scale fitted on noisy training windows")
    args = ap.parse_args()
    if args.normalize_unet_input:
        if args.model == "eeg_cnn" and not args.eeg_unet:
            ap.error("Model A requires --eeg-unet with --normalize-unet-input")
        if args.model != "eeg_cnn" and args.architecture != "unet":
            ap.error("Models B and C require --architecture unet with --normalize-unet-input")
    if args.architecture == "unet" and args.model != "eeg_cnn" and any(s != 1 for s in args.strides):
        ap.error("U-Net uses fixed stride-2 downsampling between levels; use --strides 1")
    if args.eeg_gate and args.model not in (None, "motion_adaptive"):
        ap.error("--eeg-gate requires training motion_adaptive")
    if args.eeg_unet and args.model not in (None, "eeg_cnn"):
        ap.error("--eeg-unet requires training eeg_cnn")
    if any(k < 1 or k % 2 == 0 for k in args.kernel_sizes):
        ap.error("--kernel-sizes must contain positive odd integers")
    if min(*args.strides, *args.dilations, args.epochs, args.val_trials, args.n_test, args.seeds) < 1:
        ap.error("strides, dilations, epochs, trial counts and seeds must be positive")

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    data = build_datasets(args.raw, args.n_test, args.val_trials,
                          normalize=not (args.raw_eeg or args.normalize_unet_input))
    print(", ".join(f"{split} windows: {len(ds)}" for split, ds in data.items()))
    base_val, base_test = baseline(data["val"]), baseline(data["test"])
    training_data = data
    eeg_scale = 1.0
    if args.normalize_unet_input:
        eeg_scale = data["train"].tensors[0].std(correction=0).item()
        if not np.isfinite(eeg_scale) or eeg_scale <= 0:
            raise ValueError("Training EEG must have a finite, positive standard deviation")
        training_data = {
            split: TensorDataset(x / eeg_scale, imu, y / eeg_scale)
            for split in ("train", "val")
            for x, imu, y in (data[split].tensors,)
        }
        (out / "input_normalization.json").write_text(json.dumps({
            "eeg_training_noisy_std": eeg_scale, "imu_standardized_per_trial": True,
            "reported_mse_units": "raw EEG squared",
        }, indent=2))
    grid = [
        dict(kernel_size=k, stride=s, dilation=d)
        for k, s, d in product(args.kernel_sizes, args.strides, args.dilations)
    ]
    models = {name: cls for name, cls in MODELS.items() if args.model in (None, name)}
    if args.normalize_unet_input and not args.eeg_unet:
        models.pop("eeg_cnn", None)
    rows = []
    history = {name: {} for name in models}
    scores = {name: [] for name in models}
    for seed in range(args.seeds):
        for name, cls in models.items():
            candidates = grid if name != "eeg_cnn" else [{}]
            if name == "eeg_cnn" and args.eeg_unet:
                candidates = [{"unet": True}]
            if name != "eeg_cnn" and args.architecture == "unet":
                candidates = [{**config, "unet": True} for config in candidates]
            if name == "motion_adaptive" and args.eeg_gate:
                candidates = [{**config, "eeg_gate": True} for config in candidates]
            best_mse = float("inf")
            for config in candidates:
                model, curve, mse, epoch = fit(
                    cls, config, training_data, dev, args.epochs, args.lr,
                    seed, f"seed {seed} {name} {config}",
                )
                if args.normalize_unet_input:
                    mse *= eeg_scale ** 2
                    for key in ("train_loss", "val_mse"):
                        curve[key] = [value * eeg_scale ** 2 for value in curve[key]]
                scores[name].append({"seed": seed, **config, "best_epoch": epoch,
                                     "val_mse": mse, "val_cc": curve["val_cc"][epoch - 1]})
                if mse < best_mse:
                    best_mse, best_epoch = mse, epoch
                    best_model, best_config, history[name][seed] = model, config, curve
            model_kwargs = {**best_config, "batch_norm": True}
            if args.normalize_unet_input:
                best_model.eeg_input_scale = eeg_scale
                model_kwargs["eeg_input_scale"] = eeg_scale
            checkpoint = {"model_kwargs": model_kwargs,
                          "normalize": not (args.raw_eeg or args.normalize_unet_input), "imu_standardized": True,
                          "state_dict": best_model.state_dict()}
            torch.save(checkpoint, out / f"{name}_seed{seed}_best.pt")
            result = evaluate(best_model, data["test"], dev)
            row = {"model": name, "seed": seed, **result, **best_config,
                   "params": sum(p.numel() for p in best_model.parameters()),
                   "best_epoch": best_epoch, "val_mse": best_mse}
            if name == "motion_adaptive":
                row["eeg_coefficient"] = best_model.eeg_coefficient.item()
            rows.append(row)
            for epoch, (loss, mse, cc) in enumerate(zip(
                history[name][seed]["train_loss"], history[name][seed]["val_mse"],
                history[name][seed]["val_cc"]
            ), start=1):
                print(f"seed {seed} {name} epoch {epoch}/{args.epochs} "
                      f"train={loss:.9g} val_mse={mse:.9g} val_cc={cc:.9g}")
            print(f"==> seed {seed} {name}: test mse={result['mse']:.6g} "
                  f"cc={result['cc']:.4f}", flush=True)

    (out / "grid_search.json").write_text(json.dumps(scores, indent=2))
    summarize(rows, history, base_test, base_val, out, args.seeds)


if __name__ == "__main__":
    main()
