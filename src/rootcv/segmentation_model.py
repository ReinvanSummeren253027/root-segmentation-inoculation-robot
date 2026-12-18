"""The architecture of this version's root segmentation model.

Frozen, and paired with the checkpoint named in __init__.py. See ../README.md.
"""

import torch
from torch import nn


def build_model(in_channels=1, base=16, depth=4):
    """The model, built from the arguments stored in the checkpoint as model_config."""
    return UNet(in_channels=in_channels, base=base, depth=depth)


class ConvBlock(nn.Sequential):
    """Two 3x3 convolutions, each followed by batch normalisation and ReLU."""

    def __init__(self, in_channels, out_channels):
        super().__init__(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True),
        )


class UNet(nn.Module):
    """Small U-Net with `depth` levels and base, 2*base, 4*base, ... channels.

    Patch height and width must be divisible by 2**depth (16 for depth 4)."""

    def __init__(self, in_channels=1, base=16, depth=4):
        super().__init__()
        channels = [base * 2 ** i for i in range(depth + 1)]
        self.down = nn.ModuleList([ConvBlock(in_channels, channels[0])] +
                                  [ConvBlock(channels[i], channels[i + 1]) for i in range(depth)])
        self.pool = nn.MaxPool2d(2)
        self.up = nn.ModuleList([nn.ConvTranspose2d(channels[i + 1], channels[i], 2, stride=2)
                                 for i in reversed(range(depth))])
        self.dec = nn.ModuleList([ConvBlock(2 * channels[i], channels[i]) for i in reversed(range(depth))])
        self.head = nn.Conv2d(channels[0], 1, 1)

    def forward(self, x):
        skips = []
        for i, block in enumerate(self.down):
            x = block(x if i == 0 else self.pool(x))
            skips.append(x)
        for up, dec, skip in zip(self.up, self.dec, reversed(skips[:-1])):
            x = dec(torch.cat([up(x), skip], dim=1))
        return self.head(x)
