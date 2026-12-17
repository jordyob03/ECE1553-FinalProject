import torch
import torch.nn as nn
from torch.nn.functional import interpolate

from .residual_unet import ArtifactDecoder, PyramidEncoder


def _enc(in_channels, ch, conv, stride, norm):
    return nn.Sequential(conv(in_channels, ch, stride), *norm(), nn.ReLU(),
                         conv(ch, ch), *norm(), nn.ReLU())


class MotionAdaptiveCNN(nn.Module):
    """Model 3: separate EEG / IMU encoders; a learned per-time-step gate
    (computed from the IMU features) scales how much motion information is
    fused with the EEG features. A learned scalar weights the EEG branch,
    optionally together with a channel-wise, time-varying EEG gate."""

    def __init__(self, imu_ch=6, ch=32, kernel_size=7, stride=1, dilation=1,
                 batch_norm=True, eeg_gate=False, unet=False, eeg_input_scale=1.0):
        super().__init__()
        padding = dilation * (kernel_size - 1) // 2

        def conv(in_channels, out_channels, step=1):
            return nn.Conv1d(in_channels, out_channels, kernel_size, stride=step,
                             dilation=dilation, padding=padding)

        def norm():
            return [nn.BatchNorm1d(ch)] if batch_norm else []

        self.stride = stride
        self.eeg_coefficient = nn.Parameter(torch.ones(()))
        self.eeg_input_scale = eeg_input_scale
        self.unet = unet
        if unet:
            if stride != 1:
                raise ValueError("U-Net uses fixed stride-2 downsampling between levels")
            eeg_widths = (ch // 2, ch, 2 * ch)
            imu_widths = (ch // 4, ch // 2, ch)
            self.eeg_enc = PyramidEncoder(1, eeg_widths, conv, batch_norm)
            self.imu_enc = PyramidEncoder(imu_ch, imu_widths, conv, batch_norm)
            self.gate = nn.ModuleList(nn.Sequential(conv(w, w), nn.Sigmoid()) for w in imu_widths)
            self.eeg_gate = (nn.ModuleList(nn.Sequential(conv(w, w), nn.Sigmoid()) for w in eeg_widths)
                             if eeg_gate else None)
            self.fusion = nn.ModuleList(nn.Conv1d(e + m, e, 1) for e, m in zip(eeg_widths, imu_widths))
            self.dec = ArtifactDecoder(eeg_widths, conv, batch_norm)
            return

        self.eeg_enc = _enc(1, ch, conv, stride, norm)
        self.imu_enc = _enc(imu_ch, ch, conv, stride, norm)
        self.gate = nn.Sequential(conv(ch, ch), nn.Sigmoid())
        self.dec = nn.Sequential(conv(2 * ch, ch), *norm(), nn.ReLU(), conv(ch, 1))
        self.eeg_gate = nn.Sequential(conv(ch, ch), nn.Sigmoid()) if eeg_gate else None

    def forward(self, eeg, imu):
        if self.eeg_input_scale != 1.0:
            eeg = eeg / self.eeg_input_scale
        fe, fm = self.eeg_enc(eeg), self.imu_enc(imu)
        if self.unet:
            fused = []
            for i, (eeg_level, imu_level, gate, fuse) in enumerate(zip(fe, fm, self.gate, self.fusion)):
                if self.eeg_gate is not None:
                    eeg_level = eeg_level * self.eeg_gate[i](eeg_level)
                fused.append(fuse(torch.cat([self.eeg_coefficient * eeg_level,
                                             gate(imu_level) * imu_level], dim=1)))
            return (eeg - self.dec(fused)) * self.eeg_input_scale
        if self.eeg_gate is not None:
            fe = self.eeg_gate(fe) * fe
        output = self.dec(torch.cat([self.eeg_coefficient * fe, self.gate(fm) * fm], dim=1))
        if self.stride != 1:
            output = interpolate(output, scale_factor=self.stride, mode="linear",
                                 align_corners=False)[..., :eeg.size(-1)]
        return output * self.eeg_input_scale
