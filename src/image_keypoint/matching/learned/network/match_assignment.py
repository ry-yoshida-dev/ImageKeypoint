from __future__ import annotations

import torch
from torch import nn


class MatchAssignment(nn.Module):
    """Compares the features of two images, and tells which keypoints have a match at all."""

    def __init__(self, dimension: int) -> None:
        """
        Build the layers.

        Parameters
        ----------
        dimension : int
            Channels of the features.
        """
        super().__init__()
        self.scale = dimension**-0.5
        self.matchability = nn.Linear(dimension, 1)
        self.final_proj = nn.Linear(dimension, dimension)

    def forward(self, query: torch.Tensor, gallery: torch.Tensor) -> torch.Tensor:
        """
        Compute how likely each pair is a match, looked at from both sides.

        Parameters
        ----------
        query : torch.Tensor
            Shape ``(1, M, D)``.
        gallery : torch.Tensor
            Shape ``(1, N, D)``.

        Returns
        -------
        torch.Tensor
            Product of the softmax over each side, in float32, shape ``(M, N)``.
        """
        projected_query: torch.Tensor = self.final_proj(query)
        projected_gallery: torch.Tensor = self.final_proj(gallery)
        similarity = (projected_query[0] * self.scale).float() @ projected_gallery[0].float().T
        probabilities: torch.Tensor = similarity.softmax(dim=1) * similarity.softmax(dim=0)
        return probabilities

    def matchabilities(self, features: torch.Tensor) -> torch.Tensor:
        """
        Compute how likely each keypoint has a match in the other image.

        Parameters
        ----------
        features : torch.Tensor
            Shape ``(1, N, D)``.

        Returns
        -------
        torch.Tensor
            Probabilities in float32, shape ``(N,)``.
        """
        logits: torch.Tensor = self.matchability(features)
        return logits[0, :, 0].float().sigmoid()
