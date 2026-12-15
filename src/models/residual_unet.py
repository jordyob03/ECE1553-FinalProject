"""Shared 1D U-Net encoder and decoder for the EEG denoising models."""
import torch
from torch import nn
from torch.nn import functional as F


def conv_block(inputs, outputs, conv, batch_norm):
    layers = []
    for width in (inputs, outputs):
        layers.append(conv(width, outputs))
        if batch_norm:
            layers.append(nn.BatchNorm1d(outputs))
        layers.append(nn.ReLU())
    return nn.Sequential(*layers)


class PyramidEncoder(nn.Module):
    def __init__(self, inputs, widths, conv, batch_norm):
        super().__init__()
        self.first = conv_block(inputs, widths[0], conv, batch_norm)
        self.down = nn.ModuleList(
            nn.Sequential(conv(previous, width, 2), conv_block(width, width, conv, batch_norm))
            for previous, width in zip(widths, widths[1:])
        )

    def forward(self, x):
        features = [self.first(x)]
        for layer in self.down:
            features.append(layer(features[-1]))
        return features


class ArtifactDecoder(nn.Module):
    def __init__(self, widths, conv, batch_norm):
        super().__init__()
        self.up = nn.ModuleList(
            conv_block(previous + skip, skip, conv, batch_norm)
            for previous, skip in zip(reversed(widths[1:]), reversed(widths[:-1]))
        )
        self.artifact = nn.Conv1d(widths[0], 1, 1)
        nn.init.zeros_(self.artifact.weight)
        nn.init.zeros_(self.artifact.bias)

    def forward(self, features):
        x = features[-1]
        for layer, skip in zip(self.up, reversed(features[:-1])):
            x = F.interpolate(x, size=skip.size(-1), mode="linear", align_corners=False)
            x = layer(torch.cat([x, skip], dim=1))
        return self.artifact(x)
