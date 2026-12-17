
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

### Supplementary Experiment: Residual U-Net architectures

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
python -m src.train                   # 30 epochs x 5 seeds, plain CNNs (kernel 7)
python -m src.plot_denoised           # plot held-out trials + denoised output (seed 0)
```

Options for `src.train`: `--epochs` (default 30), `--seeds` (default 5), `--lr`,
`--raw`, `--out`, `--n_val`
(validation trials, default 3), `--n_test` (test trials, default 5).

Training defaults to the plain 1D CNNs (kernel size 7, dilation 1, stride 1).
Model B concatenates EEG with six synchronized accelerometer channels as input
channels. Model C encodes EEG and acceleration separately, applies a learned EEG
scalar and a sigmoid motion gate, then decodes the fused features. Pass several
values to `--kernel-sizes`, `--dilations` or `--strides` to grid-search them
(the best configuration per model and seed is chosen on validation MSE).

Use `--architecture unet` to train residual U-Nets for Models B and C instead.
Both decoders then predict an artifact to subtract from the input EEG, fusion
happens at each skip scale, and the U-Net uses fixed stride-2 downsampling
between levels (so `--strides` must stay 1). This command reproduces the matched three-seed
comparison, with residual U-Nets for A, B, and C:

```bash
python -m src.train --architecture unet --eeg-unet --raw-eeg --kernel-sizes 7 --dilations 1 --epochs 5 --seeds 3 --out results_unet_fixed_hparams_raw_eeg
```

The normalized-input rerun uses the same fixed configuration for A, B, and C.
It scales both EEG input and training target by the noisy training EEG's
standard deviation. IMU axes are already standardized per trial. Predictions
are converted back to raw EEG units before scoring.

```bash
python -m src.train --architecture unet --eeg-unet --normalize-unet-input --kernel-sizes 7 --strides 1 --dilations 1 --epochs 5 --seeds 3 --out results_unet_fixed_hparams_normalized_inputs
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

Our primary focus is to evaluate three lightweight 1D CNN models for EEG
motion artifact denoising: EEG-only CNN (Model A), early-fusion EEG+IMU CNN
(Model B), and Motion-Adaptive CNN (Model C).

We evaluate denoising performance using mean squared error (MSE) and
Pearson correlation against the reference EEG (`eeg_1`). Lower MSE
indicates smaller reconstruction error, while higher correlation
indicates better waveform similarity.

All experiments use a trial-level split, with the best model checkpoint
selected using validation MSE. Final performance is evaluated on the
held-out test trials.

### 1. Primary Experiment: Lightweight CNN Multi-Seed Comparison

The original lightweight CNN experiment (`results_multiseed/`) trained
all three models for 30 epochs across three random seeds. The results
are reported as mean ± standard deviation over seeds.

This experiment used the earlier per-trial input normalization procedure.
Its MSE values are therefore not directly comparable with results from
the updated unnormalized preprocessing pipeline.

| Model | Test MSE ↓ | Correlation ↑ | Parameters | Mean best epoch |
|---|---:|---:|---:|---:|
| No denoising | 0.017190 | 0.7390 | — | — |
| **EEG-only CNN** | **0.002256 ± 0.000120** | **0.7619 ± 0.0022** | 14,881 | 25.7 |
| EEG + IMU CNN | 0.002875 ± 0.000149 | 0.7360 ± 0.0098 | 16,225 | 20.0 |
| Motion-Adaptive CNN | 0.002521 ± 0.000089 | 0.7496 ± 0.0004 | 37,825 | 17.3 |

All three CNNs substantially reduced MSE relative to the contaminated
input. The EEG-only CNN achieved the lowest MSE and highest correlation
among the trained models.

The Motion-Adaptive CNN performed better than the early-fusion EEG+IMU
CNN, but neither IMU-assisted model outperformed EEG-only.

This ranking was consistent across all three recorded seeds, suggesting
that the observed ordering was not caused by a single favorable
random initialization.

### 2. Lightweight CNN Hyperparameter Search with BatchNorm

We conducted an additional experiment (`results_batchnorm_grid/`)
using synchronized WFDB recordings, no per-trial input normalization,
and BatchNorm in the hidden convolutional layers.

To investigate whether convolution settings could improve the
IMU-assisted models, we performed a grid search over:

- Kernel size: 5 and 7
- Convolution stride: 1 and 2
- Dilation: 1 and 2

Eight configurations were tested for each IMU-assisted CNN.
The EEG-only CNN retained its default configuration.

For each candidate, the best checkpoint was selected using validation
MSE. This experiment contains one recorded run per configuration;
therefore, no across-seed standard deviation is reported.

| Model | Test MSE ↓ | Correlation ↑ | Parameters |
|---|---:|---:|---:|
| No denoising | 0.00012586 | **0.7390** | — |
| **EEG-only CNN** | **0.00002097** | 0.7216 | 15,073 |
| EEG + IMU CNN | 0.00031752 | 0.0669 | 11,809 |
| Motion-Adaptive CNN | 0.00002771 | 0.6144 | 38,146 |

The selected hyperparameters were:

| Model | Kernel size | Stride | Dilation |
|---|---:|---:|---:|
| EEG-only CNN | Default (7) | Default (1) | Default (1) |
| EEG + IMU CNN | 5 | 1 | 2 |
| Motion-Adaptive CNN | 7 | 2 | 1 |

The EEG-only CNN achieved the lowest test MSE among the trained models.
The Motion-Adaptive CNN performed better than early fusion, but did
not outperform EEG-only.

The early-fusion model achieved a higher MSE than the unprocessed EEG.
Although EEG-only and Motion-Adaptive CNNs reduced MSE, their
correlations were lower than the unprocessed input's correlation.

These findings indicate that reducing reconstruction error does not
necessarily improve waveform similarity.

This experiment provides additional evidence that the performance
differences are not explained solely by the initially selected
hyperparameters. However, the search was limited to eight configurations
for the IMU-assisted models and did not use multiple random seeds.

Most selected configurations reached their best validation MSE at
the final training epoch (epoch 5), so further training could
potentially change their performance.

### 3. Additional Experiment: EEG Feature Gate

We also investigated an optional EEG feature gate in the
Motion-Adaptive CNN (`results_eeg_gate/`).

The standard Motion-Adaptive CNN uses a learned sigmoid gate to
control how much IMU information contributes to the reconstructed
EEG. It also contains a learned scalar coefficient for EEG features.

The optional EEG gate extends this design by applying an additional
time-varying and channel-dependent sigmoid gate to EEG features.

The experiment used one random seed and five training epochs, with
a grid search over kernel size, stride, and dilation.

The selected configuration was:

- Kernel size: 5
- Stride: 1
- Dilation: 2
- Best epoch: 5

| Model | Test MSE ↓ | Correlation ↑ | Parameters |
|---|---:|---:|---:|
| Motion-Adaptive CNN with EEG gate | 0.00003099 | 0.6186 | 32,546 |

For reference, the standard Motion-Adaptive CNN selected in the
separate BatchNorm grid-search experiment achieved test MSE
0.00002771 and correlation 0.6144.

The EEG-gated version did not achieve a lower MSE in this comparison,
although it achieved a slightly higher correlation.

Because the two runs selected different hyperparameters and were
not repeated across multiple seeds, this comparison does not isolate
the effect of the EEG gate. A controlled experiment with matched
hyperparameters would be needed to determine whether the additional
gate is beneficial.

### Matched CNN grid search with normalized inputs

A, B, and C each screen kernel sizes 5 and 7, strides 1 and 2, and
dilations 1 and 2. Each configuration uses BatchNorm and 128 batches
per seed (0, 1, 2). The lowest mean validation MSE selects one
configuration per model. Each selected configuration is retrained for
five full epochs per seed. EEG uses a scale fitted on noisy training EEG,
and the IMU is standardized per axis and trial.

| Model | Kernel, stride, dilation | Held-out MSE (×10⁻⁵) ↓ | Pearson r ↑ |
|---|---|---:|---:|
| No denoising | — | 12.586 | 0.7390 |
| A (EEG-only) | 7, 1, 2 | 1.488 ± 0.014 | 0.7897 ± 0.0028 |
| B (Early fusion) | 7, 1, 1 | 1.495 ± 0.020 | 0.7834 ± 0.0026 |
| C (Motion-Adaptive) | 7, 1, 1 | 1.444 ± 0.016 | 0.7892 ± 0.0031 |

The [results directory](results_cnn_multiseed_grid_normalized_inputs/) contains
validation scores for every candidate and held-out scores for the selected
models. Held-out MSE is in raw EEG units.

```bash
python -m src.run_cnn_multiseed_grid
```

### Matched CNN grid search with per-trial EEG normalization

The rerun uses the same grid, three seeds, and training budgets. Both EEG
channels are divided by each trial's reference EEG standard deviation.
MSE is reported on the normalized EEG scale.

| Model | Kernel, stride, dilation | Normalized test MSE ↓ | Pearson r ↑ |
|---|---|---:|---:|
| No denoising | -- | 3.861595 | 0.7390 |
| A (EEG-only) | 7, 1, 2 | 0.447530 ± 0.002774 | 0.7874 ± 0.0020 |
| B (Early fusion) | 7, 1, 2 | 0.431324 ± 0.001500 | 0.7885 ± 0.0016 |
| C (Motion-Adaptive) | 7, 1, 2 | 0.420500 ± 0.003643 | 0.7930 ± 0.0031 |

[Per-trial EEG normalization results](results_cnn_multiseed_grid_per_trial_eeg_normalization/)

### 4. Supplementary Experiment: Matched Residual U-Nets

Although our primary focus is lightweight CNNs, we also tested
residual U-Net architectures to investigate whether a more complex
encoder-decoder design could improve IMU-assisted EEG denoising.

Unlike the lightweight CNNs, which directly predict the denoised
EEG waveform, the residual U-Nets estimate an artifact signal
and subtract it from the contaminated input.

All three models use a three-level 1D encoder-decoder with skip connections.
The encoder downsamples by two between levels. The decoder uses linear
upsampling, concatenates the corresponding skip features, and predicts an
artifact through a 1×1 convolution.

- A encodes the noisy EEG channel. [EEG-only architecture](final_report/figures/unet_model_a_eeg_only.pdf)
- B concatenates EEG and the six accelerometer channels before a shared encoder. [Early-fusion architecture](final_report/figures/unet_model_b_early_fusion.pdf)
- C uses separate EEG and IMU encoders. At each level, it scales EEG features by a learned scalar, applies a sigmoid gate to IMU features, and projects their concatenation with a 1×1 convolution. [Motion-adaptive architecture](final_report/figures/unet_model_c_motion_adaptive.pdf)

The normalized-input run used kernel size 7, dilation 1, BatchNorm1d,
and five epochs for each seed (0, 1, 2). These hyperparameters were
fixed for the comparison. Each run selected its checkpoint by validation
MSE. EEG and its training target were scaled using the noisy training
EEG standard deviation. Each IMU axis was standardized per trial.
Held-out MSE was computed after converting predictions to raw EEG units.
[Normalized-input metrics](results_unet_fixed_hparams_normalized_inputs/metrics.csv)

In that run, A had the lowest mean held-out MSE and highest correlation,
followed by B and then C. [Normalization comparison](results_unet_fixed_hparams_normalized_inputs/unet_input_normalization_comparison.png)

The superseded `results_unet/` and `results_unet_multiseed/` directories
were removed. The raw-input comparison metrics are included alongside
the normalized-input results.

The [raw EEG comparison](results_unet_fixed_hparams_normalized_inputs/raw_eeg_comparison_metrics.csv) used three random seeds,
five training epochs, and one fixed hyperparameter configuration with kernel size 7 and dilation 1. EEG was kept in raw units and IMU axes were standardized per trial.

Results are reported as mean ± standard deviation over seeds.

| Model | Test MSE ↓ | Correlation ↑ | Parameters |
|---|---:|---:|---:|
| No denoising | 0.00012586 | 0.7390 | — |
| **EEG-only U-Net** | **0.00001480 ± 0.00000033** | **0.7852 ± 0.0079** | 128,417 |
| EEG + IMU U-Net | 0.00026501 ± 0.00018133 | 0.5619 ± 0.0257 | 129,089 |
| Motion-Adaptive U-Net | 0.00001725 ± 0.00000010 | 0.7649 ± 0.0025 | 169,626 |

The EEG-only U-Net achieved the lowest test MSE and highest correlation
among the trained models.

Motion-Adaptive U-Net performed close to EEG-only and substantially
better than the early-fusion U-Net.

The early-fusion U-Net showed large variability across seeds and
a higher mean MSE than the contaminated input.

These supplementary results suggest that adding IMU features does
not automatically improve denoising, even with a more complex
encoder-decoder architecture. However, the experiment used only
five epochs, so the results should not be interpreted as a
fully converged architecture comparison.

The U-Net experiments support our analysis of feature fusion,
while the main project remains focused on lightweight CNN models
for potential wearable applications.

### 5. Overall Findings

Across the experiments, several patterns emerge:

1. **The matched normalized-input CNN grid favored Motion-Adaptive in MSE
   and EEG-only in correlation.**

2. **Motion-Adaptive fusion generally performed better than early
   EEG+IMU fusion**, suggesting that the method used to incorporate
   accelerometer information matters.

3. **Additional IMU information did not consistently improve
   denoising.** In some experiments, early fusion performed worse
   than leaving the EEG unprocessed.

4. **MSE and Pearson correlation do not always improve together.**
   A model may reduce large signal errors without better preserving
   the reference waveform's temporal pattern.

5. **The EEG-only U-Net led both U-Net comparisons.** The order of
   the fusion models changed after EEG input normalization.

These results suggest that EEG alone may provide sufficient information
for much of the denoising task in this dataset, while the usefulness
of accelerometer information depends on the fusion approach and
experimental conditions.

## Limitations and Future Work

- The dataset contains only 23 EEG trials, with 15 training,
  3 validation, and 5 testing trials in the current split.
- Trial-level splitting prevents direct overlap between training,
  validation, and test windows. However, independence between
  participants and recording sessions has not been established.
- Consecutive windows overlap by 75% and are therefore strongly
  correlated; they should not be treated as independent recordings.
- The reference EEG is recorded from a nearby electrode and is
  not a perfectly clean ground-truth signal.
- The historical CNN experiment used different normalization
  settings from the later experiments, so their MSE values
  should not be directly compared.
- Some supplementary experiments used only one seed and five
  training epochs, limiting conclusions about convergence
  and statistical reliability.
- Evaluation averages metrics across all test windows, including
  windows with little or no motion artifact. This may hide
  performance differences during strong-motion periods.
- Model parameter count provides an indication of model size,
  but wearable-device suitability has not yet been verified
  through inference latency, memory, or power measurements.

Future work could include evaluating low-, medium-, and high-motion
segments separately, testing robustness to EEG–IMU synchronization
offsets, and measuring inference performance on wearable hardware.
