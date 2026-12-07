import torch.nn as nn


def _enc(i, ch):
    return nn.Sequential(nn.Conv1d(i, ch, 7, padding=3), nn.ReLU(),
                         nn.Conv1d(ch, ch, 7, padding=3), nn.ReLU())


class MotionAdaptiveCNN(nn.Module):
    """Model 3: separate EEG / IMU encoders; a learned per-time-step gate
    (computed from the IMU features) scales how much motion information is
    fused into the EEG features."""

    def __init__(self, imu_ch=6, ch=32):
        super().__init__()
        self.eeg_enc = _enc(1, ch)
        self.imu_enc = _enc(imu_ch, ch)
        self.gate = nn.Sequential(nn.Conv1d(ch, ch, 7, padding=3), nn.Sigmoid())
        self.dec = nn.Sequential(nn.Conv1d(2 * ch, ch, 7, padding=3), nn.ReLU(),
                                 nn.Conv1d(ch, 1, 7, padding=3))

    def forward(self, eeg, imu):
        import torch
        fe, fm = self.eeg_enc(eeg), self.imu_enc(imu)
        return self.dec(torch.cat([fe, self.gate(fm) * fm], dim=1))
