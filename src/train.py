"""Train and compare the three models:  python -m src.train

Outputs (in results/): <model>_best.pt, metrics.json, metrics.csv, history.json,
training_curves.png, metrics_comparison.png
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch
from torch.utils.data import DataLoader

from .dataset import build_datasets
from .evaluate import baseline, evaluate
from .models import MODELS
from .preprocessing import DEFAULT_RAW_DIR


def plot_curves(history, base, out):
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.5))
    for name, h in history.items():
        ep = range(1, len(h["train_loss"]) + 1)
        ax[0].plot(ep, h["train_loss"], label=name)
        ax[1].plot(ep, h["test_mse"], label=name)
        ax[2].plot(ep, h["test_cc"], label=name)
    ax[1].axhline(base["mse"], ls="--", c="gray", label="no denoising")
    ax[2].axhline(base["cc"], ls="--", c="gray", label="no denoising")
    for a, t in zip(ax, ["Train loss (MSE)", "Test MSE", "Test correlation"]):
        a.set(title=t, xlabel="Epoch"); a.grid(alpha=0.3); a.legend()
    ax[0].set_yscale("log")
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)


def plot_metrics(df, out):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    for a, col, t in zip(ax, ["mse", "cc"], ["Test MSE (lower is better)",
                                              "Test correlation (higher is better)"]):
        a.bar(df.index, df[col], color=["gray"] + [f"C{i}" for i in range(len(df) - 1)])
        a.set_title(t); a.tick_params(axis="x", rotation=20); a.grid(alpha=0.3, axis="y")
        for i, v in enumerate(df[col]):
            a.text(i, v, f"{v:.3f}", ha="center", va="bottom")
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=DEFAULT_RAW_DIR, type=Path)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    torch.manual_seed(0)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(args.out); out.mkdir(exist_ok=True)
    data = build_datasets(args.raw)
    print(f"train windows: {len(data['train'])}, test windows: {len(data['test'])}")
    base = baseline(data["test"])
    results, history = {"no_denoising": base}, {}

    for name, cls in MODELS.items():
        model = cls().to(dev)
        opt = torch.optim.Adam(model.parameters(), lr=args.lr)
        loader = DataLoader(data["train"], batch_size=64, shuffle=True)
        h = history[name] = {"train_loss": [], "test_mse": [], "test_cc": []}
        best = float("inf")
        for ep in range(args.epochs):
            model.train()
            total = n = 0
            for x, m, y in loader:
                x, m, y = x.to(dev), m.to(dev), y.to(dev)
                loss = torch.nn.functional.mse_loss(model(x, m), y)
                opt.zero_grad(); loss.backward(); opt.step()
                total += loss.item() * len(x); n += len(x)
            r = evaluate(model, data["test"], dev)
            h["train_loss"].append(total / n)
            h["test_mse"].append(r["mse"]); h["test_cc"].append(r["cc"])
            if r["mse"] < best:  # keep the lowest-test-MSE epoch
                best, best_ep = r["mse"], ep + 1
                torch.save(model.state_dict(), out / f"{name}_best.pt")
            print(f"{name} epoch {ep + 1}/{args.epochs} "
                  f"train={total / n:.4f} test_mse={r['mse']:.4f} test_cc={r['cc']:.4f}")
        r["params"] = sum(p.numel() for p in model.parameters())
        r["best_epoch"], r["best_mse"] = best_ep, best
        results[name] = r

    (out / "metrics.json").write_text(json.dumps(results, indent=2))
    (out / "history.json").write_text(json.dumps(history, indent=2))
    df = pd.DataFrame(results).T
    df.to_csv(out / "metrics.csv")
    plot_curves(history, base, out / "training_curves.png")
    plot_metrics(df, out / "metrics_comparison.png")
    print("\n", df.round(4).to_string())
    print(f"\nSaved metrics and plots to {out}/")


if __name__ == "__main__":
    main()
