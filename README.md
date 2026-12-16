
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

This project primarily investigates three lightweight 1D CNN architectures
for EEG motion artifact denoising (implemented in `src/models/`):

1. **Model A — EEG-only CNN:** Uses contaminated EEG alone to predict
   the denoised EEG signal. This serves as the baseline for evaluating
   whether additional movement information is useful.

2. **Model B — EEG + IMU CNN (Early Fusion):** Concatenates the contaminated
   EEG with six accelerometer channels at the input and uses a CNN to
   reconstruct the denoised EEG.

3. **Model C — Motion-Adaptive CNN:** Uses separate EEG and accelerometer
   encoders. A learned sigmoid gate controls the contribution of
   accelerometer features before fusion with EEG features. A learned
   scalar coefficient also weights the EEG features.

All three lightweight CNNs directly predict the denoised EEG waveform.
They use BatchNorm in their hidden convolutional layers by default.

### Additional experiment: Residual U-Net architectures

We also evaluate residual U-Net versions of the three models to investigate
whether more complex architectures improve denoising performance.

The U-Net models use encoder-decoder structures with skip connections.
Unlike the lightweight CNNs, they predict the artifact component, which
is subtracted from the contaminated EEG to produce the denoised signal.

We compare EEG-only, early-fusion EEG+IMU, and motion-adaptive residual
U-Nets using matched encoder-decoder configurations. These experiments
serve as supporting comparisons; the primary focus remains the
lightweight CNN models for potential wearable applications.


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


## Preprocessing

EEG and accelerometer signals are loaded from the synchronized PhysioBank
(WFDB) recordings. PhysioNet aligned the signals using recorded trigger
events and resampled the accelerometer channels to the EEG sampling
frequency of 2048 Hz.

EEG and accelerometer signals are then jointly downsampled to 256 Hz.
EEG is high-pass filtered at 0.5 Hz to reduce baseline drift.
Training uses EEG and accelerometer readings without per-trial input
normalization (the default setting). All three models use BatchNorm
after their hidden feature convolutions.

The Motion-Adaptive CNN learns a scalar EEG feature coefficient,
initialized to 1, alongside its IMU gate.

Five seconds are trimmed from each end of each trial to remove
filtering transients. Each trial is divided into 1-second windows
containing 256 samples, with a 0.25-second hop (75% overlap).

To prevent overlapping windows from leaking between datasets,
complete trials are assigned to training, validation, and testing
sets before window generation:

| Dataset | Trials | Purpose |
|---|---|---|
| Training | 1–15 | Optimize model parameters |
| Validation | 16–18 | Select hyperparameters and the best checkpoint |
| Testing | 19–23 | Evaluate the final selected model |

This trial-level split prevents overlapping windows from being
shared across the three datasets. However, it does not necessarily
guarantee participant-level independence.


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

Training defaults to residual U-Nets for Models B and C. Model B concatenates
EEG with six synchronized accelerometer channels before encoding. Model C
encodes EEG and acceleration separately, applies a learned EEG scalar and
sigmoid motion gate, then fuses features at each skip scale. Both decoders
predict an artifact to subtract from the input EEG. Model A remains the EEG-only CNN.
Use `--architecture cnn` to train the original B and C.

U-Net search varies `--kernel-sizes` and `--dilations` and uses fixed stride-2
downsampling between levels. This command reproduces the matched three-seed
comparison, with residual U-Nets for A, B, and C:

```bash
python -m src.train --architecture unet --eeg-unet --kernel-sizes 7 --dilations 1 --epochs 5 --seeds 3 --out results_unet_multiseed
```

Use `--eeg-unet` to evaluate Model A with the same residual U-Net encoder and
decoder as Model B, using EEG as its only input:

```bash
python -m src.train --model eeg_cnn --eeg-unet --epochs 5 --seeds 3 --out results_eeg_only_unet
```

The best epoch of each model is chosen on the validation trials. The test
trials are scored once, using that checkpoint, after training finishes.
Each candidate configuration is trained once per seed, and the tables report mean ± std over
seeds. `python -m src.plot_denoised --seed N` plots the checkpoints of seed N.

If a long run is interrupted, rebuild the summary for the seeds that finished
(from the saved log and checkpoints):

```bash
python -m src.train --epochs 30 --seeds 5 --out results_multiseed 2>&1 | tee train_full.log
python -m src.aggregate --log train_full.log --out results_multiseed
```

For a single-seed Model C run with the optional EEG gate:

```bash
python -m src.train --model motion_adaptive --architecture cnn --eeg-gate --seeds 1 --epochs 5 --out results_eeg_gate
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
