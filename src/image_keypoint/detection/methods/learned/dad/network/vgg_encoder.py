from __future__ import annotations

import torch
from torch import nn


class VggEncoder(nn.Module):
    """VGG with batch normalization up to its fourth pooling, read before every pooling."""

    def __init__(self, stage_depths: tuple[int, int, int, int]) -> None:
        """
        Build the layers.

        Parameters
        ----------
        stage_depths : tuple[int, int, int, int]
            Convolutions of the stages with 64, 128, 256 and 512 channels: one, one, two and
            two in VGG-11; two, two, four and four in VGG-19.
        """
        super().__init__()
        layers: list[nn.Module] = []
        input_dimension = 3
        for dimension, depth in zip((64, 128, 256, 512), stage_depths, strict=True):
            for _ in range(depth):
                layers += [
                    nn.Conv2d(input_dimension, dimension, kernel_size=3, padding=1),
                    nn.BatchNorm2d(dimension),
                    nn.ReLU(inplace=True),
                ]
                input_dimension = dimension
            layers.append(nn.MaxPool2d(2))
        self.layers = nn.ModuleList(layers[:-1])

    def forward(self, pixels: torch.Tensor) -> list[torch.Tensor]:
        """
        Compute features at four scales.

        Parameters
        ----------
        pixels : torch.Tensor
            Image, shape ``(B, 3, H, W)``.

        Returns
        -------
        list[torch.Tensor]
            Features of 64, 128, 256 and 512 channels at a scale of 1, 1/2, 1/4 and 1/8.
        """
        scales: list[torch.Tensor] = []
        features = pixels
        for layer in self.layers:
            if isinstance(layer, nn.MaxPool2d):
                scales.append(features)
            features = layer(features)
        return [*scales, features]
