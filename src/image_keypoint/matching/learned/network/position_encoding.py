from __future__ import annotations

import torch
from torch import nn


class PositionEncoding(nn.Module):
    """Learned rotary encoding: every position turns pairs of channels by its own angles."""

    def __init__(self, input_dimension: int, head_dimension: int) -> None:
        """
        Build the layers.

        Parameters
        ----------
        input_dimension : int
            Numbers that describe a position.
        head_dimension : int
            Channels per attention head.
        """
        super().__init__()
        self.Wr = nn.Linear(input_dimension, head_dimension // 2, bias=False)

    def forward(self, positions: torch.Tensor) -> torch.Tensor:
        """
        Encode positions.

        Parameters
        ----------
        positions : torch.Tensor
            Shape ``(B, N, input_dimension)``.

        Returns
        -------
        torch.Tensor
            Cosines and sines of the angles, shape ``(2, B, 1, N, head_dimension)``.
        """
        angles: torch.Tensor = self.Wr(positions)
        return torch.stack((angles.cos(), angles.sin()))[:, :, None].repeat_interleave(2, dim=-1)

    @staticmethod
    def rotate(encoding: torch.Tensor, features: torch.Tensor) -> torch.Tensor:
        """
        Turn features by an encoding.

        Parameters
        ----------
        encoding : torch.Tensor
            Output of `forward`.
        features : torch.Tensor
            Shape ``(B, heads, N, head_dimension)``.

        Returns
        -------
        torch.Tensor
            Turned features of the same shape.
        """
        first, second = features.reshape(*features.shape[:-1], -1, 2).unbind(dim=-1)
        turned = torch.stack((-second, first), dim=-1).flatten(start_dim=-2)
        return features * encoding[0] + turned * encoding[1]
