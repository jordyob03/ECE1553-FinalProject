"""Architecture diagrams for the three CNNs used in results_standardized/.

Configuration matches that run: ch=32, kernel 7, stride 1, dilation 1, BatchNorm on,
no EEG gate, plain CNN (not U-Net). Writes presentation_figures/architecture_*.{png,svg}.
"""
import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "presentation_figures"
RES = ROOT / "results_standardized"

per_seed = {r["model"]: r for r in csv.DictReader(open(RES / "metrics_per_seed.csv"))}
PARAMS = {k: int(v["params"]) for k, v in per_seed.items()}
ALPHA = float(per_seed["motion_adaptive"]["eeg_coefficient"])

INK, MUTED = "#3C4043", "#868B90"
C = {"A": "#1F77B4", "B": "#FF7F0E", "C": "#2CA02C"}
IO_FILL, IO_EDGE = "#F2F2F2", "#9AA0A6"
T = 256  # samples per 1 s window

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})


def tint(hex_color, a):
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    mix = lambda c: int(255 - (255 - c) * a)
    return f"#{mix(r):02X}{mix(g):02X}{mix(b):02X}"


def block(ax, x, y, w, h, title, sub="", shape=None, color=None, io=False):
    """(x, y) = centre. Returns anchor points."""
    fc = IO_FILL if io else tint(color, 0.16)
    ec = IO_EDGE if io else color
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h,
                                boxstyle="round,pad=0,rounding_size=1.2",
                                fc=fc, ec=ec, lw=1.4))
    ax.text(x, y + (1.6 if sub else 0), title, ha="center", va="center",
            fontsize=10, color=INK, weight="bold")
    if sub:
        ax.text(x, y - 2.6, sub, ha="center", va="center", fontsize=8.5, color=INK)
    if shape:
        ax.text(x, y - h / 2 - 2.2, shape, ha="center", va="top", fontsize=8, color=MUTED,
                family="DejaVu Sans Mono")
    return {"l": (x - w / 2, y), "r": (x + w / 2, y), "t": (x, y + h / 2), "b": (x, y - h / 2)}


def node(ax, x, y, label, color, r=3.0):
    ax.add_patch(FancyBboxPatch((x - r, y - r), 2 * r, 2 * r, boxstyle="round,pad=0,rounding_size=1.5",
                                fc="white", ec=color, lw=1.4))
    ax.text(x, y, label, ha="center", va="center", fontsize=11, color=INK, weight="bold")
    return {"l": (x - r, y), "r": (x + r, y), "t": (x, y + r), "b": (x, y - r)}


def arrow(ax, p, q, color=INK, label=None, label_off=(0, 1.6), rad=0.0):
    ax.annotate("", xy=q, xytext=p,
                arrowprops=dict(arrowstyle="-|>", color=color, lw=1.2, mutation_scale=11,
                                shrinkA=0, shrinkB=0, connectionstyle=f"arc3,rad={rad}"))
    if label:
        mx, my = (p[0] + q[0]) / 2 + label_off[0], (p[1] + q[1]) / 2 + label_off[1]
        ax.text(mx, my, label, ha="left", va="bottom", fontsize=8.5, color=MUTED)


def conv_label(cin, cout):
    return f"Conv1d {cin}→{cout}"


BNR = "k=7 · BN · ReLU"
LIN = "k=7 · linear"


def setup(ax, title, color, params, xmax=120, ymax=40):
    ax.set_xlim(0, xmax)
    ax.set_ylim(0, ymax)
    ax.axis("off")
    ax.text(0, ymax - 1, title, ha="left", va="top", fontsize=13, weight="bold", color=color)
    ax.text(xmax, ymax - 1, f"{params:,} parameters", ha="right", va="top", fontsize=10,
            color=MUTED, family="DejaVu Sans Mono")


def model_a(ax):
    setup(ax, "Model A · EEG-only CNN", C["A"], PARAMS["eeg_cnn"], ymax=30)
    y, w, h = 13, 15, 11
    xs = [8, 28, 48, 68, 88, 109]
    b = [block(ax, xs[0], y, 12, h, "Noisy EEG", "x", f"[1 × {T}]", io=True),
         block(ax, xs[1], y, w, h, conv_label(1, 32), BNR, f"[32 × {T}]", C["A"]),
         block(ax, xs[2], y, w, h, conv_label(32, 32), BNR, f"[32 × {T}]", C["A"]),
         block(ax, xs[3], y, w, h, conv_label(32, 32), BNR, f"[32 × {T}]", C["A"]),
         block(ax, xs[4], y, w, h, conv_label(32, 1), LIN, f"[1 × {T}]", C["A"]),
         block(ax, xs[5], y, 14, h, "Denoised EEG", "ŷ", f"[1 × {T}]", io=True)]
    for p, q in zip(b, b[1:]):
        arrow(ax, p["r"], q["l"])


def model_b(ax):
    setup(ax, "Model B · EEG + IMU early-fusion CNN", C["B"], PARAMS["eeg_imu_cnn"], ymax=46)
    y, w, h = 20, 15, 11
    eeg = block(ax, 7, 31, 11, 9, "Noisy EEG", "x", None, io=True)
    imu = block(ax, 7, 9, 11, 9, "IMU (6 axes)", "z-scored", None, io=True)
    ax.text(7, 31 - 6.6, f"[1 × {T}]", ha="center", fontsize=8, color=MUTED, family="DejaVu Sans Mono")
    ax.text(7, 9 - 6.6, f"[6 × {T}]", ha="center", fontsize=8, color=MUTED, family="DejaVu Sans Mono")
    cat = block(ax, 22, y, 9, h, "Concat", "channels", f"[7 × {T}]", C["B"])
    arrow(ax, eeg["r"], cat["l"])
    arrow(ax, imu["r"], cat["l"])
    xs = [39, 57, 75, 93]
    b = [cat,
         block(ax, xs[0], y, w, h, conv_label(7, 32), BNR, f"[32 × {T}]", C["B"]),
         block(ax, xs[1], y, w, h, conv_label(32, 32), BNR, f"[32 × {T}]", C["B"]),
         block(ax, xs[2], y, w, h, conv_label(32, 32), BNR, f"[32 × {T}]", C["B"]),
         block(ax, xs[3], y, w, h, conv_label(32, 1), LIN, f"[1 × {T}]", C["B"]),
         block(ax, 111, y, 14, h, "Denoised EEG", "ŷ", f"[1 × {T}]", io=True)]
    for p, q in zip(b, b[1:]):
        arrow(ax, p["r"], q["l"])
    ax.text(66, 40.5, "Same backbone as A; only the first layer sees 7 input channels",
            ha="center", fontsize=8.5, color=MUTED, style="italic")


def model_c(ax):
    setup(ax, "Model C · Motion-Adaptive CNN (gated fusion)", C["C"], PARAMS["motion_adaptive"],
          ymax=78)
    w, h = 15.5, 11
    ye, ym, yg = 56, 26, 8
    # EEG branch
    e0 = block(ax, 7, ye, 12, h, "Noisy EEG", "x", f"[1 × {T}]", io=True)
    e1 = block(ax, 23, ye, w, h, conv_label(1, 32), BNR, f"[32 × {T}]", C["C"])
    e2 = block(ax, 41, ye, w, h, conv_label(32, 32), BNR, f"[32 × {T}]", C["C"])
    ax.text(32, ye + 9.5, "EEG encoder Eₓ  →  hₓ", ha="center", fontsize=9, color=C["C"], weight="bold")
    a = node(ax, 58, ye, "×α", C["C"], r=3)
    ax.text(58, ye - 5, f"learned scalar\nα = {ALPHA:.2f}", ha="center", va="top", fontsize=8,
            color=MUTED)
    for p, q in [(e0, e1), (e1, e2), (e2, a)]:
        arrow(ax, p["r"], q["l"])
    # IMU branch
    m0 = block(ax, 7, ym, 12, h, "IMU (6 axes)", "z-scored", f"[6 × {T}]", io=True)
    m1 = block(ax, 23, ym, w, h, conv_label(6, 32), BNR, f"[32 × {T}]", C["C"])
    m2 = block(ax, 41, ym, w, h, conv_label(32, 32), BNR, f"[32 × {T}]", C["C"])
    ax.text(32, ym + 9.5, "IMU encoder Eₘ  →  hₘ", ha="center", fontsize=9, color=C["C"], weight="bold")
    for p, q in [(m0, m1), (m1, m2)]:
        arrow(ax, p["r"], q["l"])
    g = block(ax, 61, yg, 18, 9.5, "Gate G", "Conv 32→32 + sigmoid", None, C["C"])
    mul = node(ax, 72, ym, "⊙", C["C"], r=3)
    bx = m2["r"][0] + 2.5
    arrow(ax, m2["r"], mul["l"])
    ax.plot([bx, bx], [ym, yg], color=INK, lw=1.2)
    arrow(ax, (bx, yg), g["l"])
    ax.plot([g["r"][0], mul["b"][0]], [yg, yg], color=INK, lw=1.2)
    arrow(ax, (mul["b"][0], yg), mul["b"])
    ax.text(mul["b"][0] + 1.2, yg + 7, "σ(G(hₘ)) ∈ (0,1)", ha="left", fontsize=8, color=MUTED)
    ax.text(bx + 1, ym + 1.2, "hₘ", ha="left", va="bottom", fontsize=8.5, color=MUTED)
    # fusion + decoder
    cat = block(ax, 82, (ye + ym) / 2, 9, 13, "Concat", "channels", f"[64 × {T}]", C["C"])
    arrow(ax, a["r"], (cat["l"][0], cat["l"][1] + 3), label="α·hₓ", label_off=(1, 0.5))
    arrow(ax, mul["r"], (cat["l"][0], cat["l"][1] - 3), label="σ(G(hₘ)) ⊙ hₘ", label_off=(-11, 1))
    d1 = block(ax, 98, cat["r"][1], w, h, conv_label(64, 32), BNR, None, C["C"])
    ax.text(98 + w / 2 + 1, cat["r"][1] - h / 2 - 1.5, f"[32 × {T}]", ha="left", va="top",
            fontsize=8, color=MUTED, family="DejaVu Sans Mono")
    d2 = block(ax, 98, cat["r"][1] - 22, w, h, conv_label(32, 1), LIN, f"[1 × {T}]", C["C"])
    out = block(ax, 113, cat["r"][1] - 22, 13, h, "Denoised EEG", "ŷ", f"[1 × {T}]", io=True)
    ax.text(98, cat["r"][1] + 9.5, "Decoder D", ha="center", fontsize=9, color=C["C"], weight="bold")
    arrow(ax, cat["r"], d1["l"])
    arrow(ax, d1["b"], d2["t"])
    arrow(ax, d2["r"], out["l"])
    ax.text(60, 72, "ŷ = D( [ α·Eₓ(x) ,  σ(G(Eₘ(m))) ⊙ Eₘ(m) ] )", ha="center", fontsize=11,
            color=INK)


def save(fig, name):
    for ext in ("png", "svg"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=300 if ext == "png" else None, bbox_inches="tight",
                    facecolor="white")
    plt.close(fig)


for name, fn, size in [("architecture_A_eeg_only", model_a, (12, 2.8)),
                       ("architecture_B_early_fusion", model_b, (12, 4.2)),
                       ("architecture_C_motion_adaptive", model_c, (12, 7.0))]:
    fig, ax = plt.subplots(figsize=size)
    fn(ax)
    save(fig, name)

fig, axes = plt.subplots(3, 1, figsize=(12, 14), gridspec_kw={"height_ratios": [2.8, 4.2, 7.0]})
for ax, fn in zip(axes, (model_a, model_b, model_c)):
    fn(ax)
fig.text(0.5, 0.005, "All convolutions: kernel 7, stride 1, dilation 1, 'same' padding · "
         "input windows of 256 samples (1 s @ 256 Hz) · trained with Adam (lr 1e-3), MSE, batch 64",
         ha="center", fontsize=9, color=MUTED)
fig.tight_layout(rect=(0, 0.015, 1, 1))
save(fig, "architecture_all")
print("saved to", OUT)
