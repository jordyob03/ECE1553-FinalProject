"""Load PhysioNet trials and turn them into aligned (noisy, imu, clean) arrays.

Despite what the dataset README implies, channel 2 (eeg_2) is the one that
shows motion artifacts and channel 1 (eeg_1) is the clean reference (verified:
eeg_2 variance jumps during accelerometer motion, eeg_1 does not). So eeg_2 is
the noisy input and eeg_1 the denoising target.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, resample_poly

EEG_FS, ACC_FS, FS = 2048, 200, 256  # FS = common working rate
TRIM = 5  # seconds trimmed from each end of a trial
COLS = ["idx", "eeg_1", "eeg_2", "eeg_trig", "a1x", "a1y", "a1z",
        "a2x", "a2y", "a2z", "acc_trig"]
ACC_COLS = ["a1x", "a1y", "a1z", "a2x", "a2y", "a2z"]


def load_trial(path):
    """Return (noisy[T], clean[T], imu[6, T]) at FS Hz, normalised."""
    df = pd.read_csv(path, header=None, names=COLS)
    eeg = df[["eeg_1", "eeg_2"]].dropna().to_numpy().T
    acc = df[ACC_COLS].dropna().to_numpy().T

    eeg = resample_poly(eeg, FS, EEG_FS, axis=1)
    t_old = np.arange(acc.shape[1]) / ACC_FS
    t_new = np.arange(eeg.shape[1]) / FS
    acc = np.stack([np.interp(t_new, t_old, a) for a in acc])

    b, a = butter(2, 0.5 / (FS / 2), "high")  # drop DC / drift
    eeg = filtfilt(b, a, eeg, axis=1)
    acc = acc - acc.mean(axis=1, keepdims=True)

    scale = eeg[0].std() + 1e-8  # normalise by the clean channel
    eeg = eeg / scale
    acc = acc / (acc.std(axis=1, keepdims=True) + 1e-8)
    e = TRIM * FS  # cut filter start-up / end transients
    sl = slice(e, eeg.shape[1] - e)
    return (eeg[1, sl].astype(np.float32), eeg[0, sl].astype(np.float32),
            acc[:, sl].astype(np.float32))


def trial_files(raw_dir):
    return sorted(Path(raw_dir).glob("Trial*.csv"),
                  key=lambda p: int(p.stem.replace("Trial", "")))


def window(noisy, clean, imu, size=FS, stride=FS // 4):  # 1 s windows, 0.25 s hop
    n = min(len(noisy), len(clean), imu.shape[1])
    starts = range(0, n - size + 1, stride)
    X = np.stack([noisy[s:s + size] for s in starts])
    Y = np.stack([clean[s:s + size] for s in starts])
    M = np.stack([imu[:, s:s + size] for s in starts])
    return X[:, None], M, Y[:, None]
