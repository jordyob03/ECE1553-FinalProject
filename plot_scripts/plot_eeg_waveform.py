
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from PIL import Image, ImageDraw

# ============================================================
# 1. FILE PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

SOURCE = (
    ROOT
    / "results_multiseed"
    / "denoised"
    / "eeg_19.png"
)

OUTPUT_DIR = ROOT / "presentation_figures"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

PNG_FILE = OUTPUT_DIR / "eeg_waveform_2x2.png"
SVG_FILE = OUTPUT_DIR / "eeg_waveform_2x2.svg"

if not SOURCE.exists():
    raise FileNotFoundError(
        f"Original waveform image not found:\n{SOURCE}"
    )

# ============================================================
# 2. LOAD ORIGINAL IMAGE
# ============================================================

image = Image.open(SOURCE).convert("RGB")
W, H = image.size

print("Loaded:", SOURCE)
print("Original image dimensions:", W, "x", H)

# ============================================================
# 3. CROP SETTINGS
# ============================================================

# The original image contains 4 rows and 2 columns.
# We extract the four RIGHT-column waveform plots.
#
# The previous LEFT = 0.665 was too aggressive
# and cut off negative signs on the y-axis.
#
# We now retain more space on the left and remove
# only the unwanted edge from the neighboring plot.

LEFT = 0.647
RIGHT = 0.997

ROW_RANGES = [
    (0.040, 0.270),  # Noisy EEG
    (0.288, 0.514),  # EEG-only
    (0.526, 0.760),  # EEG + IMU
    (0.768, 0.998),  # Motion-Adaptive
]

# The far-left strip of each crop may contain the
# right border of the neighboring full-recording plot.
#
# Remove only that strip, preserving the zoomed plot's
# y-axis tick labels.
#
# These values are proportional to original width.
STRIP_END = 0.655

panels = []

for top, bottom in ROW_RANGES:

    crop_box = (
        int(LEFT * W),
        int(top * H),
        int(RIGHT * W),
        int(bottom * H),
    )

    panel = image.crop(crop_box)

    # Remove the unwanted neighboring-plot border.
    panel_draw = ImageDraw.Draw(panel)

    strip_width = max(
        0,
        int((STRIP_END - LEFT) * W)
    )

    if strip_width > 0:
        panel_draw.rectangle(
            (0, 0, strip_width, panel.height),
            fill="white"
        )

    panels.append(panel)

# ============================================================
# 4. FIGURE STYLE
# ============================================================

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
    "svg.fonttype": "none",
})

fig = plt.figure(
    figsize=(16, 9),
    facecolor="white"
)

# Main title
fig.text(
    0.5,
    0.965,
    "EEG Waveform Reconstruction",
    ha="center",
    va="center",
    fontsize=26,
    fontweight="bold",
    color="#202020"
)

# Subtitle
fig.text(
    0.5,
    0.923,
    "Held-out Trial 19 | 68-78 seconds",
    ha="center",
    va="center",
    fontsize=14,
    color="#666666"
)

# ============================================================
# 5. FOUR PANEL POSITIONS
# ============================================================

# [left, bottom, width, height]
positions = [
    [0.055, 0.575, 0.420, 0.265],
    [0.555, 0.575, 0.420, 0.265],
    [0.055, 0.235, 0.420, 0.245],
    [0.555, 0.235, 0.420, 0.245],
]

titles = [
    "Original Contaminated EEG",
    "EEG-only CNN",
    "EEG + IMU CNN",
    "Motion-Adaptive CNN",
]

title_positions = [
    (0.265, 0.865),
    (0.765, 0.865),
    (0.265, 0.515),
    (0.765, 0.515),
]

# Display the original cropped waveforms
for panel, position in zip(panels, positions):

    ax = fig.add_axes(position)

    ax.imshow(
        panel,
        interpolation="none",
        aspect="auto"
    )

    ax.axis("off")

# Titles outside the plot images
for title, (x, y) in zip(titles, title_positions):

    fig.text(
        x,
        y,
        title,
        ha="center",
        va="center",
        fontsize=17,
        fontweight="bold",
        color="#202020"
    )

# ============================================================
# 6. SHARED COLOR LEGEND
# ============================================================

legend_handles = [
    Line2D(
        [0], [0],
        color="#777777",
        lw=2.5,
        label="Reference EEG"
    ),
    Line2D(
        [0], [0],
        color="#D62728",
        lw=2.5,
        label="Noisy EEG"
    ),
    Line2D(
        [0], [0],
        color="#1F77B4",
        lw=2.5,
        label="EEG-only CNN"
    ),
    Line2D(
        [0], [0],
        color="#FF7F0E",
        lw=2.5,
        label="EEG + IMU CNN"
    ),
    Line2D(
        [0], [0],
        color="#2CA02C",
        lw=2.5,
        label="Motion-Adaptive CNN"
    ),
]

fig.legend(
    handles=legend_handles,
    loc="lower center",
    bbox_to_anchor=(0.5, 0.125),
    ncol=5,
    fontsize=11,
    frameon=False,
    handlelength=2.0,
    columnspacing=1.6
)

# ============================================================
# 7. FOOTER
# ============================================================

fig.text(
    0.5,
    0.070,
    "Historical CNN experiment | "
    "10-second interval selected by noisy-reference discrepancy",
    ha="center",
    va="center",
    fontsize=10.5,
    color="#666666"
)

# ============================================================
# 8. SAVE
# ============================================================

fig.savefig(
    PNG_FILE,
    dpi=300,
    facecolor="white"
)

fig.savefig(
    SVG_FILE,
    facecolor="white"
)

print("\nGenerated figures:")
print("PNG:", PNG_FILE)
print("SVG:", SVG_FILE)

plt.show()
