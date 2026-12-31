from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from .convolution import GatedConvolution


class UpBlock(nn.Module):
    """Doubles the resolution of the coarse features and merges the finer ones into them."""

    def __init__(self, coarse_dimension: int, fine_dimension: int, output_dimension: int) -> None:
        """
        Build the layers.

        Parameters
        ----------
        coarse_dimension : int
            Channels of the coarse features.
        fine_dimension : int
            Channels of the features at twice the resolution.
        output_dimension : int
            Channels of the output.
        """
        super().__init__()
        self.conv = GatedConvolution(
            coarse_dimension + fine_dimension, output_dimension, is_first=False
        )

    def forward(self, coarse: torch.Tensor, fine: torch.Tensor) -> torch.Tensor:
        """
        Merge two scales.

        Parameters
        ----------
        coarse : torch.Tensor
            Shape ``(B, coarse_dimension, H / 2, W / 2)``.
        fine : torch.Tensor
            Shape ``(B, fine_dimension, H, W)``.

        Returns
        -------
        torch.Tensor
            Shape ``(B, output_dimension, H, W)``.
        """
        upsampled = F.interpolate(coarse, scale_factor=2, mode="bilinear", align_corners=False)
        merged: torch.Tensor = self.conv(torch.cat((upsampled, fine), dim=1))
        return merged
