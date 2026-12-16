"""Load synchronized PhysioNet EEG records as (noisy, clean, imu) arrays.

Despite what the dataset README implies, channel 2 (eeg_2) is the one that
shows motion artifacts and channel 1 (eeg_1) is the clean reference (verified:
eeg_2 variance jumps during accelerometer motion, eeg_1 does not). So eeg_2 is
the noisy input and eeg_1 the denoising target.
"""
from pathlib import Path

import numpy as np
import wfdb
from scipy.signal import butter, filtfilt, resample_poly

DEFAULT_RAW_DIR = Path("data/raw/physionet/wfdb")
RECORD_FS, FS = 2048, 256
TRIM = 5  # seconds trimmed from each end of a trial
SIGNAL_CHANNELS = [0, 1, 3, 4, 5, 6, 7, 8]  # two EEG channels and six accelerometer axes


def load_trial(path, normalize=False):
    """Return (noisy[T], clean[T], imu[6, T]) at FS Hz.

    imu is always standardised per axis; EEG is divided by the clean
    channel's std (over the trimmed trial) if normalize=True, else left raw.
    """
    record = wfdb.rdrecord(str(Path(path).with_suffix("")), channels=SIGNAL_CHANNELS)
    if record.fs != RECORD_FS:
        raise ValueError(f"{path}: expected a synchronized {RECORD_FS} Hz record, got {record.fs} Hz")
    signals = resample_poly(record.p_signal.T, FS, RECORD_FS, axis=1)
    eeg, acc = signals[:2], signals[2:]

    b, a = butter(2, 0.5 / (FS / 2), "high")  # drop DC / drift
    eeg = filtfilt(b, a, eeg, axis=1)
    # The accelerometer always gets per-trial mean removal + standardisation.
    # Raw axes carry large, trial-specific DC offsets (gravity / orientation,
    # |mean| up to ~10 vs. motion std ~0.1-1) that are ~1000x the EEG scale and
    # differ between train and test trials, which breaks early fusion.
    acc = acc - acc.mean(axis=1, keepdims=True)
    acc = acc / (acc.std(axis=1, keepdims=True) + 1e-8)
    e = TRIM * FS  # cut filter start-up / end transients
    sl = slice(e, eeg.shape[1] - e)
    if normalize:
        # scale both EEG channels by the clean channel's std over the trimmed
        # trial (pre-experiment transients would otherwise inflate the scale)
        eeg = eeg / (eeg[0, sl].std() + 1e-8)
    return (eeg[1, sl].astype(np.float32), eeg[0, sl].astype(np.float32),
            acc[:, sl].astype(np.float32))


def trial_files(raw_dir):
    files = sorted(Path(raw_dir).glob("eeg_*.hea"),
                   key=lambda p: int(p.stem.removeprefix("eeg_")))
    if not files:
        raise FileNotFoundError(f"No PhysioNet WFDB headers (eeg_*.hea) in {raw_dir}")
    return files


def window(noisy, clean, imu, size=FS, stride=FS // 4):  # 1 s windows, 0.25 s hop
    n = min(len(noisy), len(clean), imu.shape[1])
    starts = range(0, n - size + 1, stride)
    X = np.stack([noisy[s:s + size] for s in starts])
    Y = np.stack([clean[s:s + size] for s in starts])
    M = np.stack([imu[:, s:s + size] for s in starts])
    return X[:, None], M, Y[:, None]
