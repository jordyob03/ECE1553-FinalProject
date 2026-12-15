"""Rebuild the summary tables/plots from an interrupted `src.train` run.

    python -m src.aggregate --log train_full.log --out results_multiseed

Uses every seed for which ALL models finished. Per-epoch history and best
epochs come from the training log; test metrics are recomputed exactly from the
saved <model>_seed<S>_best.pt checkpoints.
"""
import argparse
import re
from pathlib import Path

import torch

from .dataset import build_datasets
from .evaluate import baseline, evaluate
from .models import MODELS
from .preprocessing import DEFAULT_RAW_DIR
from .train import summarize

EPOCH = re.compile(r"seed (\d+) (\w+) epoch (\d+)/\d+ train=([\d.]+) "
                   r"val_mse=([\d.]+) val_cc=(-?[\d.]+)")
DONE = re.compile(r"==> seed (\d+) (\w+): test")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default="train_full.log")
    ap.add_argument("--out", default="results_multiseed")
    ap.add_argument("--raw", default=DEFAULT_RAW_DIR, type=Path)
    ap.add_argument("--n_val", type=int, default=3)
    ap.add_argument("--n_test", type=int, default=5)
    args = ap.parse_args()
    out = Path(args.out)

    history = {name: {} for name in MODELS}
    finished = set()
    for line in Path(args.log).read_text().splitlines():
        if m := EPOCH.match(line):
            seed, name, _, tr, vm, vc = m.groups()
            h = history[name].setdefault(int(seed), {"train_loss": [], "val_mse": [], "val_cc": []})
            h["train_loss"].append(float(tr)); h["val_mse"].append(float(vm)); h["val_cc"].append(float(vc))
        elif m := DONE.match(line):
            finished.add((int(m.group(1)), m.group(2)))
    seeds = sorted(s for s in {s for s, _ in finished}
                   if all((s, n) in finished for n in MODELS))
    print("complete seeds:", seeds)
    history = {n: {s: h[s] for s in seeds} for n, h in history.items()}

    data = build_datasets(args.raw, args.n_test, args.n_val)
    base_val, base = baseline(data["val"]), baseline(data["test"])
    rows = []
    for seed in seeds:
        for name, cls in MODELS.items():
            model = cls(); model.load_state_dict(torch.load(out / f"{name}_seed{seed}_best.pt"))
            r = evaluate(model, data["test"])
            vm = history[name][seed]["val_mse"]
            rows.append({"model": name, "seed": seed, **r,
                         "best_epoch": vm.index(min(vm)) + 1, "val_mse": min(vm),
                         "params": sum(p.numel() for p in model.parameters())})
    summarize(rows, history, base, base_val, out, len(seeds))


if __name__ == "__main__":
    main()
