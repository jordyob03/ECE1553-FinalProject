import torch.nn as nn
from torch.nn.functional import interpolate

from .residual_unet import ArtifactDecoder, PyramidEncoder


class EEGCNN(nn.Module):
    """Model A: EEG-only CNN or residual U-Net."""

    def __init__(self, ch=32, batch_norm=True, unet=False, eeg_input_scale=1.0,
                 kernel_size=7, stride=1, dilation=1):
        super().__init__()
        self.stride = stride
        self.unet = unet
        self.eeg_input_scale = eeg_input_scale
        if unet:
            def conv(inputs, outputs, stride=1):
                return nn.Conv1d(inputs, outputs, 7, stride=stride, padding=3)

            widths = (ch // 2, ch, 2 * ch)
            self.encoder = PyramidEncoder(1, widths, conv, batch_norm)
            self.decoder = ArtifactDecoder(widths, conv, batch_norm)
            return

        def norm():
            return [nn.BatchNorm1d(ch)] if batch_norm else []

        padding = dilation * (kernel_size - 1) // 2

        def conv(inputs, outputs, step=1):
            return nn.Conv1d(inputs, outputs, kernel_size, stride=step,
                             dilation=dilation, padding=padding)

        self.net = nn.Sequential(
            conv(1, ch, stride), *norm(), nn.ReLU(),
            conv(ch, ch), *norm(), nn.ReLU(),
            conv(ch, ch), *norm(), nn.ReLU(),
            conv(ch, 1),
        )

    def forward(self, eeg, imu=None):
        if self.eeg_input_scale != 1.0:
            eeg = eeg / self.eeg_input_scale
        if self.unet:
            return (eeg - self.decoder(self.encoder(eeg))) * self.eeg_input_scale
        output = self.net(eeg)
        if self.stride != 1:
            output = interpolate(output, scale_factor=self.stride, mode="linear",
                                 align_corners=False)[..., :eeg.size(-1)]
        return output * self.eeg_input_scale
