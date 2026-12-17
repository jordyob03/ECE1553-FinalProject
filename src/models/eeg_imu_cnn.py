import torch
import torch.nn as nn
from torch.nn.functional import interpolate

from .residual_unet import ArtifactDecoder, PyramidEncoder


class EEGIMUCNN(nn.Module):
    """Model 2: EEG and IMU concatenated as input channels (early fusion)."""

    def __init__(self, imu_ch=6, ch=32, kernel_size=7, stride=1, dilation=1,
                 batch_norm=True, unet=False, eeg_input_scale=1.0):
        super().__init__()
        padding = dilation * (kernel_size - 1) // 2

        def conv(in_channels, out_channels, step=1):
            return nn.Conv1d(in_channels, out_channels, kernel_size, stride=step,
                             dilation=dilation, padding=padding)

        def norm():
            return [nn.BatchNorm1d(ch)] if batch_norm else []

        self.stride = stride
        self.eeg_input_scale = eeg_input_scale
        self.unet = unet
        if unet:
            if stride != 1:
                raise ValueError("U-Net uses fixed stride-2 downsampling between levels")
            widths = (ch // 2, ch, 2 * ch)
            self.encoder = PyramidEncoder(1 + imu_ch, widths, conv, batch_norm)
            self.decoder = ArtifactDecoder(widths, conv, batch_norm)
            return

        self.net = nn.Sequential(
            conv(1 + imu_ch, ch, stride), *norm(), nn.ReLU(),
            conv(ch, ch), *norm(), nn.ReLU(),
            conv(ch, ch), *norm(), nn.ReLU(),
            conv(ch, 1),
        )

    def forward(self, eeg, imu):
        if self.eeg_input_scale != 1.0:
            eeg = eeg / self.eeg_input_scale
        inputs = torch.cat([eeg, imu], dim=1)
        if self.unet:
            return (eeg - self.decoder(self.encoder(inputs))) * self.eeg_input_scale
        output = self.net(inputs)
        if self.stride != 1:
            output = interpolate(output, scale_factor=self.stride, mode="linear",
                                 align_corners=False)[..., :eeg.size(-1)]
        return output * self.eeg_input_scale
