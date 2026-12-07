import torch
import torch.nn as nn


class EEGIMUCNN(nn.Module):
    """Model 2: EEG and IMU concatenated as input channels (early fusion)."""

    def __init__(self, imu_ch=6, ch=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(1 + imu_ch, ch, 7, padding=3), nn.ReLU(),
            nn.Conv1d(ch, ch, 7, padding=3), nn.ReLU(),
            nn.Conv1d(ch, ch, 7, padding=3), nn.ReLU(),
            nn.Conv1d(ch, 1, 7, padding=3),
        )

    def forward(self, eeg, imu):
        return self.net(torch.cat([eeg, imu], dim=1))
