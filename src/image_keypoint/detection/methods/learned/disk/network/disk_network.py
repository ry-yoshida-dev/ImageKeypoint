"""
The network of DISK (Tyszkiewicz, Fua and Trulls, 2020).

Adapted from https://github.com/cvlab-epfl/disk and its version in Kornia, both Apache-2.0:
rewritten for inference with the names of the published weights.
"""

from __future__ import annotations

from typing import ClassVar

import torch
import torch.nn.functional as F
from torch import nn

from .convolution import GatedConvolution
from .up_block import UpBlock


class DiskNetwork(nn.Module):
    """U-Net that gives every pixel a keypoint score and a descriptor."""

    DESCRIPTOR_DIMENSION: ClassVar[int] = 128
    SIZE_DIVISOR: ClassVar[int] = 16

    def __init__(self) -> None:
        super().__init__()
        down_dimensions = (3, 16, 32, 64, 64, 64)
        self.path_down = nn.ModuleList(
            nn.Sequential(
                nn.Identity() if index == 0 else nn.AvgPool2d(2),
                GatedConvolution(
                    down_dimensions[index], down_dimensions[index + 1], is_first=index == 0
                ),
            )
            for index in range(5)
        )
        self.path_up = nn.ModuleList(
            (
                UpBlock(64, 64, 64),
                UpBlock(64, 64, 64),
                UpBlock(64, 32, 64),
                UpBlock(64, 16, self.DESCRIPTOR_DIMENSION + 1),
            )
        )

    def forward(self, pixels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Score and describe every pixel of one image.

        Parameters
        ----------
        pixels : torch.Tensor
            RGB values in ``[0, 1]``, shape ``(1, 3, H, W)``.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor]
            Keypoint logits, shape ``(H, W)``, and descriptors, shape ``(128, H, W)``, not
            normalized.
        """
        height, width = pixels.shape[-2:]
        divisor = self.SIZE_DIVISOR
        padded = F.pad(pixels, (0, -width % divisor, 0, -height % divisor))
        scales: list[torch.Tensor] = []
        features = padded
        for layer in self.path_down:
            features = layer(features)
            scales.append(features)
        for layer, finer in zip(self.path_up, reversed(scales[:-1]), strict=True):
            features = layer(features, finer)
        features = features[0, :, :height, :width]
        return features[self.DESCRIPTOR_DIMENSION], features[: self.DESCRIPTOR_DIMENSION]
