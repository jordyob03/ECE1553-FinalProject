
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
EEG is high-passed at 0.5 Hz. Training uses EEG and accelerometer readings
without per-trial input normalization. All three models use BatchNorm after
their hidden feature convolutions. The Motion-Adaptive CNN learns a scalar
EEG feature coefficient, initialized to 1, alongside its IMU gate.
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
python -m src.train                   # 30 epochs x 5 seeds, grid search for B and C
python -m src.plot_denoised           # plot held-out trials + denoised output (seed 0)
```

Options for `src.train`: `--epochs` (default 30), `--seeds` (default 5), `--lr`,
`--raw`, `--out`, `--n_val`
(validation trials, default 3), `--n_test` (test trials, default 5).

The best epoch of each model is chosen on the validation trials. The test
trials are scored once, using that checkpoint, after training finishes.
Every model is trained once per seed, and the tables report mean ± std over
seeds. `python -m src.plot_denoised --seed N` plots the checkpoints of seed N.

If a long run is interrupted, rebuild the summary for the seeds that finished
(from the saved log and checkpoints):

```bash
python -m src.train --epochs 30 --seeds 5 --out results_multiseed 2>&1 | tee train_full.log
python -m src.aggregate --log train_full.log --out results_multiseed
```

For a single-seed Model C run with the optional EEG gate:

```bash
python -m src.train --model motion_adaptive --eeg-gate --seeds 1 --epochs 5 --out results_eeg_gate
```

The EEG gate applies a Conv1D and sigmoid to produce a weight per channel
and time step, in addition to the learned EEG scalar.

Outputs in `results/`:

| File | Contents |
|---|---|
| `<model>_seed<S>_best.pt` | weights of the lowest-validation-MSE epoch for each model and seed |
| `metrics.csv` / `metrics.json` | test MSE and correlation (mean and std over seeds), parameter count, mean best epoch |
| `metrics_per_seed.csv` | selected hyperparameters and test metrics per model and seed |
| `grid_search.json` | validation metrics per configuration and seed |
| `history.json` | per-epoch train loss and validation metrics |
| `training_curves.png` | train loss, validation MSE and validation correlation per epoch (mean ± std over seeds) |
| `metrics_comparison.png` | bar charts of test metrics with std error bars |
| `denoised/eeg_N.png` | each held-out trial: contaminated input vs. each model's output vs. clean reference |

Metrics are MSE and correlation against the clean channel (`eeg_1`), computed
on EEG in the WFDB records' physical units.

## Results

Historical results with per-trial input normalization. Test-set metrics, mean ± std over 3 seeds, 30 epochs per run (from
`results_multiseed/`). Each model's checkpoint was chosen on the validation
trials; the test trials were scored once.

| Model | MSE | Correlation | Mean best epoch |
|---|---|---|---|
| No denoising | 0.0172 | 0.739 | – |
| EEG-only CNN | 0.0023 ± 0.0001 | 0.762 ± 0.002 | 25.7 |
| EEG + IMU CNN | 0.0029 ± 0.0001 | 0.736 ± 0.010 | 20.0 |
| Motion-Adaptive CNN | 0.0025 ± 0.0001 | 0.750 ± 0.000 | 17.3 |

- All three models cut MSE by about 6-7x relative to the contaminated input.
- The ranking (EEG-only best, then Motion-Adaptive, then EEG + IMU) is the same
  on every seed, and the seed-to-seed spread is smaller than the gaps between
  models.
- Adding the accelerometer data has **not** improved denoising in this setup.
  Gating the IMU features (Motion-Adaptive) works better than plain
  concatenation, but neither beats EEG-only.
- Correlation barely moves from the no-denoising value (0.74), so most of the
  MSE gain comes from removing large motion bursts rather than improving
  waveform shape.

## Limitations

- Only 3 seeds, 3 validation and 5 test trials, so differences between models are noisy.
- Metrics average over all windows, most of which contain no artifact.
