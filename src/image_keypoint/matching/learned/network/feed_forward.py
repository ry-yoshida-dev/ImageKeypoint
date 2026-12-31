from __future__ import annotations

import torch
from torch import nn


class FeedForward(nn.Sequential):
    """Perceptron that merges an attention message into the features, with a shortcut."""

    def __init__(self, dimension: int) -> None:
        """
        Build the layers.

        Parameters
        ----------
        dimension : int
            Channels of the features and of the message.
        """
        super().__init__(
            nn.Linear(2 * dimension, 2 * dimension),
            nn.LayerNorm(2 * dimension),
            nn.GELU(),
            nn.Linear(2 * dimension, dimension),
        )

    def merge(self, features: torch.Tensor, message: torch.Tensor) -> torch.Tensor:
        """
        Merge a message.

        Parameters
        ----------
        features : torch.Tensor
            Shape ``(B, N, D)``.
        message : torch.Tensor
            Shape ``(B, N, D)``.

        Returns
        -------
        torch.Tensor
            Shape ``(B, N, D)``.
        """
        merged: torch.Tensor = self(torch.cat((features, message), dim=-1))
        return features + merged
