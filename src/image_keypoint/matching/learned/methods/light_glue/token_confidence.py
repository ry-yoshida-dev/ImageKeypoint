from __future__ import annotations

import torch
from torch import nn


class TokenConfidence(nn.Module):
    """Tells which keypoints later layers would no longer change."""

    def __init__(self, dimension: int) -> None:
        """
        Build the layers.

        Parameters
        ----------
        dimension : int
            Channels of the features.
        """
        super().__init__()
        self.token = nn.Sequential(nn.Linear(dimension, 1), nn.Sigmoid())

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """
        Compute the confidence of each keypoint.

        Parameters
        ----------
        features : torch.Tensor
            Shape ``(1, N, D)``.

        Returns
        -------
        torch.Tensor
            Values in ``[0, 1]`` in float32, shape ``(N,)``.
        """
        confidences: torch.Tensor = self.token(features)
        return confidences[0, :, 0].float()
