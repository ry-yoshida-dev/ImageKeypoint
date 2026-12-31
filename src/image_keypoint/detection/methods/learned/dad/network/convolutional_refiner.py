from __future__ import annotations

import torch
from torch import nn


class ConvolutionalRefiner(nn.Module):
    """Depthwise convolution blocks with one shortcut around them."""

    def __init__(
        self, input_dimension: int, hidden_dimension: int, output_dimension: int, block_count: int
    ) -> None:
        """
        Build the layers.

        Parameters
        ----------
        input_dimension : int
            Channels of the input.
        hidden_dimension : int
            Channels of the blocks.
        output_dimension : int
            Channels of the output.
        block_count : int
            Number of depthwise blocks.
        """
        super().__init__()
        self.block1 = self._block(input_dimension, hidden_dimension, kernel_size=1, groups=1)
        self.hidden_blocks = nn.Sequential(
            *(
                self._block(
                    hidden_dimension, hidden_dimension, kernel_size=5, groups=hidden_dimension
                )
                for _ in range(block_count)
            )
        )
        self.out_conv = nn.Conv2d(hidden_dimension, output_dimension, 1)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """
        Apply the blocks.

        Parameters
        ----------
        features : torch.Tensor
            Shape ``(B, input_dimension, H, W)``.

        Returns
        -------
        torch.Tensor
            Shape ``(B, output_dimension, H, W)``.
        """
        projected: torch.Tensor = self.block1(features)
        refined: torch.Tensor = self.out_conv((self.hidden_blocks(projected) + projected) / 1.4)
        return refined

    @staticmethod
    def _block(
        input_dimension: int, output_dimension: int, kernel_size: int, groups: int
    ) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(
                input_dimension,
                output_dimension,
                kernel_size,
                padding=kernel_size // 2,
                groups=groups,
            ),
            nn.BatchNorm2d(output_dimension),
            nn.ReLU(inplace=True),
            nn.Conv2d(output_dimension, output_dimension, 1),
        )
