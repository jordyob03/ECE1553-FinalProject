import torch.nn as nn


class EEGCNN(nn.Module):
    """Model 1: EEG-only CNN. Ignores the IMU input."""

    def __init__(self, ch=32, batch_norm=True):
        super().__init__()

        def norm():
            return [nn.BatchNorm1d(ch)] if batch_norm else []

        self.net = nn.Sequential(
            nn.Conv1d(1, ch, 7, padding=3), *norm(), nn.ReLU(),
            nn.Conv1d(ch, ch, 7, padding=3), *norm(), nn.ReLU(),
            nn.Conv1d(ch, ch, 7, padding=3), *norm(), nn.ReLU(),
            nn.Conv1d(ch, 1, 7, padding=3),
        )

    def forward(self, eeg, imu=None):
        return self.net(eeg)
