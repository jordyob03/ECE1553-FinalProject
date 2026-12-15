
# EEG Motion Artifact Denoising

## Overview

This project investigates deep learning
architectures for removing motion artifacts from EEG
signals using movement information from inertial sensors.

The objective is to determine whether incorporating
movement information and adaptive feature fusion can
improve EEG denoising while maintaining computational
efficiency for potential wearable applications.

## Models

Three architectures are compared (all in `src/models/`):

1. EEG-only CNN: denoises the EEG alone
2. EEG + IMU CNN: accelerometer channels concatenated with the EEG as input
3. Motion-Adaptive CNN: separate EEG / IMU encoders, with a learned gate
   controlling how much motion information is fused in

## Dataset

The project uses the publicly available
Motion Artifact Contaminated fNIRS and EEG dataset
from PhysioNet.

Dataset:
https://physionet.org/content/motion-artifact/1.0.0/

The synchronized PhysioBank (WFDB) EEG records for trials 1–23 are included in
[`data/raw/physionet/wfdb/`](data/raw/physionet/wfdb/), with source and license information.

Each trial is about 9 minutes with two EEG channels and two 3-axis
accelerometers. PhysioNet aligned the channels using the recorded trigger
edges and resampled the accelerometer signals to the EEG rate of 2048 Hz.
The loader uses EEG2 as the noisy input and EEG1 as the reference.

### Preprocessing

EEG and accelerometer signals are jointly downsampled to 256 Hz.
EEG is high-passed at 0.5 Hz and normalised by the reference channel's std.
Each accelerometer axis is standardised per trial.
5 s are trimmed from each end of a trial (filter transients). Trials are cut
into 1 s windows with a 0.25 s hop. Trials are split into train (1-15),
validation (16-18) and test (19-23). The split is by whole trial, so no window
overlap leaks between sets.

## Technologies

- Python
- PyTorch
- NumPy
- SciPy
- Pandas
- MNE
- Matplotlib
- JupyterLab

## Setup

Clone the repository:

```bash
git clone <repository-url>
```

Create and activate the environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Register the Jupyter kernel:

```bash
python -m ipykernel install --user \
    --name eeg-denoising \
    --display-name "Python (EEG Denoising)"
```

## Running the experiment

From the project root, with the environment active:

```bash
python -m src.train                   # 30 epochs x 5 seeds, all three models
python -m src.plot_denoised           # plot held-out trials + denoised output (seed 0)
```

Options for `src.train`: `--epochs` (default 30), `--seeds` (default 5), `--lr`,
`--raw`, `--out`, `--n_val`
(validation trials, default 3), `--n_test` (test trials, default 5).

The best epoch of each model is chosen on the validation trials. The test
trials are scored once, using that checkpoint, after training finishes.
Every model is trained once per seed, and the tables report mean ± std over
seeds. `python -m src.plot_denoised --seed N` plots the checkpoints of seed N.

Outputs in `results/`:

| File | Contents |
|---|---|
| `<model>_seed<S>_best.pt` | weights of the lowest-validation-MSE epoch for each model and seed |
| `metrics.csv` / `metrics.json` | test MSE and correlation (mean and std over seeds), parameter count, mean best epoch |
| `metrics_per_seed.csv` | one row per model and seed |
| `history.json` | per-epoch train loss and validation metrics |
| `training_curves.png` | train loss, validation MSE and validation correlation per epoch (mean ± std over seeds) |
| `metrics_comparison.png` | bar charts of test metrics with std error bars |
| `denoised/eeg_N.png` | each held-out trial: contaminated input vs. each model's output vs. clean reference |

Metrics are MSE and correlation against the clean channel (`eeg_1`), computed
on normalised signals.

## Preliminary results (5 epochs)

These results were generated with the original CSV pipeline and no validation
split (best epoch picked on the test trials). Re-run `python -m src.train` to
regenerate them.

| Model | MSE | Correlation |
|---|---|---|
| No denoising | 0.0187 | 0.744 |
| EEG-only CNN | 0.0031 | 0.758 |
| EEG + IMU CNN | 0.0058 | 0.713 |
| Motion-Adaptive CNN | 0.0052 | 0.741 |

All models cut MSE substantially, but adding IMU data has not yet helped.
These are short, single-seed runs.

## Limitations

- Only 3 validation and 5 test trials, so differences between models are noisy.
- Metrics average over all windows, most of which contain no artifact.
