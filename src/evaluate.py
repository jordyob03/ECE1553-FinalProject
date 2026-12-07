import torch
from torch.utils.data import DataLoader


@torch.no_grad()
def evaluate(model, ds, device="cpu"):
    """Return dict of MSE and correlation coefficient vs. clean channel."""
    model.eval()
    mse = cc = n = 0
    for x, m, y in DataLoader(ds, batch_size=128):
        x, m, y = x.to(device), m.to(device), y.to(device)
        p = model(x, m)
        mse += ((p - y) ** 2).mean(dim=(1, 2)).sum().item()
        pc, yc = p - p.mean(-1, keepdim=True), y - y.mean(-1, keepdim=True)
        cc += ((pc * yc).sum(-1) / (pc.norm(dim=-1) * yc.norm(dim=-1) + 1e-8)).sum().item()
        n += len(x)
    return {"mse": mse / n, "cc": cc / n}


@torch.no_grad()
def baseline(ds):
    """Metrics of the raw contaminated input (no denoising)."""
    class Id(torch.nn.Module):
        def forward(self, x, m): return x
    return evaluate(Id(), ds)
