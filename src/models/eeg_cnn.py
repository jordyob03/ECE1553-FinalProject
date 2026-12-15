import torch.nn as nn

from .residual_unet import ArtifactDecoder, PyramidEncoder


class EEGCNN(nn.Module):
    """Model A: EEG-only CNN or residual U-Net."""

    def __init__(self, ch=32, batch_norm=True, unet=False):
        super().__init__()
        self.unet = unet
        if unet:
            def conv(inputs, outputs, stride=1):
                return nn.Conv1d(inputs, outputs, 7, stride=stride, padding=3)

            widths = (ch // 2, ch, 2 * ch)
            self.encoder = PyramidEncoder(1, widths, conv, batch_norm)
            self.decoder = ArtifactDecoder(widths, conv, batch_norm)
            return

        def norm():
            return [nn.BatchNorm1d(ch)] if batch_norm else []

        self.net = nn.Sequential(
            nn.Conv1d(1, ch, 7, padding=3), *norm(), nn.ReLU(),
            nn.Conv1d(ch, ch, 7, padding=3), *norm(), nn.ReLU(),
            nn.Conv1d(ch, ch, 7, padding=3), *norm(), nn.ReLU(),
            nn.Conv1d(ch, 1, 7, padding=3),
        )

    def forward(self, eeg, imu=None):
        if self.unet:
            return eeg - self.decoder(self.encoder(eeg))
        return self.net(eeg)
