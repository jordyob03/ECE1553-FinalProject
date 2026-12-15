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
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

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
            a.text(i, v, f"{v:.4f}" if col == "mse" else f"{v:.3f}", ha="center", va="bottom")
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
    agg = agg.loc[["no_denoising", *MODELS]]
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



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=DEFAULT_RAW_DIR, type=Path)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--seeds", type=int, default=5, help="number of seeds (0..N-1)")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--out", default="results")
    ap.add_argument("--n_val", type=int, default=3, help="validation trials")
    ap.add_argument("--n_test", type=int, default=5, help="held-out test trials")
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(args.out); out.mkdir(exist_ok=True)
    data = build_datasets(args.raw, args.n_test, args.n_val)
    print(f"windows: train {len(data['train'])}, val {len(data['val'])}, "
          f"test {len(data['test'])}")
    base_val, base = baseline(data["val"]), baseline(data["test"])

    rows, history = [], {name: {} for name in MODELS}
    for seed in range(args.seeds):
        for name, cls in MODELS.items():
            torch.manual_seed(seed)
            model = cls().to(dev)
            opt = torch.optim.Adam(model.parameters(), lr=args.lr)
            loader = DataLoader(data["train"], batch_size=64, shuffle=True)
            h = history[name][seed] = {"train_loss": [], "val_mse": [], "val_cc": []}
            ckpt = out / f"{name}_seed{seed}_best.pt"
            best = float("inf")
            for ep in range(args.epochs):
                model.train()
                total = n = 0
                for x, m, y in loader:
                    x, m, y = x.to(dev), m.to(dev), y.to(dev)
                    loss = torch.nn.functional.mse_loss(model(x, m), y)
                    opt.zero_grad(); loss.backward(); opt.step()
                    total += loss.item() * len(x); n += len(x)
                v = evaluate(model, data["val"], dev)
                h["train_loss"].append(total / n)
                h["val_mse"].append(v["mse"]); h["val_cc"].append(v["cc"])
                if v["mse"] < best:  # keep the lowest-validation-MSE epoch
                    best, best_ep = v["mse"], ep + 1
                    torch.save(model.state_dict(), ckpt)
                print(f"seed {seed} {name} epoch {ep + 1}/{args.epochs} "
                      f"train={total / n:.4f} val_mse={v['mse']:.4f} "
                      f"val_cc={v['cc']:.4f}", flush=True)
            # test trials are scored once, with the best-validation checkpoint
            model.load_state_dict(torch.load(ckpt))
            r = evaluate(model, data["test"], dev)
            rows.append({"model": name, "seed": seed, **r, "best_epoch": best_ep,
                         "val_mse": best,
                         "params": sum(p.numel() for p in model.parameters())})
            print(f"==> seed {seed} {name}: test mse={r['mse']:.4f} cc={r['cc']:.4f} "
                  f"(best epoch {best_ep})", flush=True)

    summarize(rows, history, base, base_val, out, args.seeds)

if __name__ == "__main__":
    main()
