import torch
import torch.nn as nn
from torch.nn.functional import interpolate


def _enc(in_channels, ch, conv, stride, norm):
    return nn.Sequential(conv(in_channels, ch, stride), *norm(), nn.ReLU(),
                         conv(ch, ch), *norm(), nn.ReLU())


class MotionAdaptiveCNN(nn.Module):
    """Model 3: separate EEG / IMU encoders; a learned per-time-step gate
    (computed from the IMU features) scales how much motion information is
    fused with the EEG features. A learned scalar weights the EEG branch,
    optionally together with a channel-wise, time-varying EEG gate."""

    def __init__(self, imu_ch=6, ch=32, kernel_size=7, stride=1, dilation=1,
                 batch_norm=True, eeg_gate=False):
        super().__init__()
        padding = dilation * (kernel_size - 1) // 2

        def conv(in_channels, out_channels, step=1):
            return nn.Conv1d(in_channels, out_channels, kernel_size, stride=step,
                             dilation=dilation, padding=padding)

        def norm():
            return [nn.BatchNorm1d(ch)] if batch_norm else []

        self.stride = stride
        self.eeg_coefficient = nn.Parameter(torch.ones(()))
        self.eeg_enc = _enc(1, ch, conv, stride, norm)
        self.imu_enc = _enc(imu_ch, ch, conv, stride, norm)
        self.gate = nn.Sequential(conv(ch, ch), nn.Sigmoid())
        self.dec = nn.Sequential(conv(2 * ch, ch), *norm(), nn.ReLU(), conv(ch, 1))
        self.eeg_gate = nn.Sequential(conv(ch, ch), nn.Sigmoid()) if eeg_gate else None

    def forward(self, eeg, imu):
        fe, fm = self.eeg_enc(eeg), self.imu_enc(imu)
        if self.eeg_gate is not None:
            fe = self.eeg_gate(fe) * fe
        output = self.dec(torch.cat([self.eeg_coefficient * fe, self.gate(fm) * fm], dim=1))
        if self.stride != 1:
            output = interpolate(output, scale_factor=self.stride, mode="linear",
                                 align_corners=False)[..., :eeg.size(-1)]
        return output
