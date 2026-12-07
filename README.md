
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

The project initially uses the publicly available
Motion Artifact Contaminated fNIRS and EEG dataset
from PhysioNet.

Dataset:
https://physionet.org/content/motion-artifact/1.0.0/

Download the EEG CSVs into `data/raw/physionet/EEG-csv/` (`Trial1.csv` ...
`Trial23.csv`).

Each trial is about 9 minutes with two EEG channels (2048 Hz) and two 3-axis
accelerometers (200 Hz). **Note:** the dataset README says channel 1 is
contaminated, but the data shows the opposite. `eeg_2` varies with
accelerometer motion and `eeg_1` does not. So `eeg_2` is used as the noisy
input and `eeg_1` as the clean target.

### Preprocessing

EEG is resampled to 256 Hz and the accelerometers are interpolated to match.
Signals are high-passed at 0.5 Hz, normalised by the clean channel's std, and
5 s are trimmed from each end of a trial (filter transients). Trials are cut
into 1 s windows with a 0.25 s hop. Trials 19-23 are held out for testing
(split by trial, so no window overlap leaks between train and test).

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
python -m src.train --epochs 15       # train all three models
python -m src.plot_denoised           # plot held-out trials + denoised output
```

Options for `src.train`: `--epochs`, `--lr`, `--raw`, `--out`.

Outputs in `results/`:

| File | Contents |
|---|---|
| `<model>_best.pt` | weights of the lowest-test-MSE epoch for each model |
| `metrics.csv` / `metrics.json` | final-epoch MSE, correlation, parameter count, best epoch |
| `history.json` | per-epoch train loss and test metrics |
| `training_curves.png` | train loss, test MSE and test correlation per epoch |
| `metrics_comparison.png` | bar charts of final metrics |
| `denoised/TrialN.png` | each held-out trial: contaminated input vs. each model's output vs. clean reference |

Metrics are MSE and correlation against the clean channel (`eeg_1`), computed
on normalised signals.

## Preliminary results (5 epochs)

| Model | MSE | Correlation |
|---|---|---|
| No denoising | 0.0187 | 0.744 |
| EEG-only CNN | 0.0031 | 0.758 |
| EEG + IMU CNN | 0.0058 | 0.713 |
| Motion-Adaptive CNN | 0.0052 | 0.741 |

All models cut MSE substantially, but adding IMU data has not yet helped.
These are short, single-seed runs.

## Limitations

- No validation set: the "best" checkpoint is chosen on the test trials, so
  `best_mse` is slightly optimistic.
- Only 5 test trials and one seed, so differences between models are noisy.
- Metrics average over all windows, most of which contain no artifact.
