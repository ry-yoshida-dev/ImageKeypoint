from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from .deformable_convolution import DeformableConvolution


class ConvolutionBlock(nn.Module):
    """Two normalized convolutions, with a shortcut around them in all stages but the first."""

    def __init__(
        self,
        input_dimension: int,
        output_dimension: int,
        *,
        is_residual: bool,
        is_deformable: bool,
    ) -> None:
        """
        Build the layers.

        Parameters
        ----------
        input_dimension : int
            Channels of the input.
        output_dimension : int
            Channels of the output.
        is_residual : bool
            Whether the input is projected and added to the output.
        is_deformable : bool
            Whether the convolutions move their sampling positions.
        """
        super().__init__()
        self.conv1 = self._convolution(input_dimension, output_dimension, is_deformable)
        self.bn1 = nn.BatchNorm2d(output_dimension)
        self.conv2 = self._convolution(output_dimension, output_dimension, is_deformable)
        self.bn2 = nn.BatchNorm2d(output_dimension)
        self.downsample = nn.Conv2d(input_dimension, output_dimension, 1) if is_residual else None

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """
        Apply the block.

        Parameters
        ----------
        features : torch.Tensor
            Shape ``(B, input_dimension, H, W)``.

        Returns
        -------
        torch.Tensor
            Shape ``(B, output_dimension, H, W)``.
        """
        output: torch.Tensor = self.bn2(self.conv2(F.selu(self.bn1(self.conv1(features)))))
        if self.downsample is not None:
            output = output + self.downsample(features)
        return F.selu(output)

    @staticmethod
    def _convolution(input_dimension: int, output_dimension: int, is_deformable: bool) -> nn.Module:
        if is_deformable:
            return DeformableConvolution(input_dimension, output_dimension)
        return nn.Conv2d(input_dimension, output_dimension, kernel_size=3, padding=1, bias=False)
