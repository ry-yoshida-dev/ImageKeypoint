from __future__ import annotations

import torch
from torch import nn
from torchvision.ops import deform_conv2d


class DeformableConvolution(nn.Module):
    """3 x 3 convolution whose nine sampling positions the network moves per pixel."""

    def __init__(self, input_dimension: int, output_dimension: int) -> None:
        """
        Build the layers.

        Parameters
        ----------
        input_dimension : int
            Channels of the input.
        output_dimension : int
            Channels of the output.
        """
        super().__init__()
        self.offset_conv = nn.Conv2d(input_dimension, 18, kernel_size=3, padding=1)
        self.regular_conv = nn.Conv2d(
            input_dimension, output_dimension, kernel_size=3, padding=1, bias=False
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """
        Convolve at the moved positions.

        Parameters
        ----------
        features : torch.Tensor
            Shape ``(B, input_dimension, H, W)``.

        Returns
        -------
        torch.Tensor
            Shape ``(B, output_dimension, H, W)``.
        """
        limit = max(features.shape[-2:]) / 4.0
        offsets: torch.Tensor = self.offset_conv(features).clamp(-limit, limit)
        convolved: torch.Tensor = deform_conv2d(
            features, offsets, self.regular_conv.weight, self.regular_conv.bias, padding=(1, 1)
        )
        return convolved
