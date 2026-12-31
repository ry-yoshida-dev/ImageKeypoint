"""
The matching network of LoMa.

Adapted from https://github.com/davnords/LoMa, MIT License: rewritten for inference with the
names of the published weights.
"""

from __future__ import annotations

from typing import ClassVar

import torch
from torch import nn

from ...network import AttentionLayer, MatchAssignment, PositionEncoding
from .model import LomaModel


class LomaNetwork(nn.Module):
    """Nine attention layers over the keypoints of two images."""

    LAYER_COUNT: ClassVar[int] = 9
    HEAD_DIMENSION: ClassVar[int] = 64

    def __init__(self, model: LomaModel) -> None:
        """
        Build the layers.

        Parameters
        ----------
        model : LomaModel
            Network to build.
        """
        super().__init__()
        dimension = model.dimension
        input_dimension = model.descriptor_model.dimension
        self.input_proj = (
            nn.Identity() if input_dimension == dimension else nn.Linear(input_dimension, dimension)
        )
        self.posenc = PositionEncoding(2, self.HEAD_DIMENSION)
        self.transformers = nn.ModuleList(
            AttentionLayer(dimension, dimension // self.HEAD_DIMENSION)
            for _ in range(self.LAYER_COUNT)
        )
        self.assignment = MatchAssignment(dimension)

    def forward(
        self,
        query: torch.Tensor,
        gallery: torch.Tensor,
        query_positions: torch.Tensor,
        gallery_positions: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute how likely each pair of keypoints is a match.

        Parameters
        ----------
        query : torch.Tensor
            Descriptors, shape ``(1, M, D)``.
        gallery : torch.Tensor
            Descriptors, shape ``(1, N, D)``.
        query_positions : torch.Tensor
            Positions from ``-1`` to ``1`` along each image side, shape ``(1, M, 2)``.
        gallery_positions : torch.Tensor
            Positions in the same form, shape ``(1, N, 2)``.

        Returns
        -------
        torch.Tensor
            Probabilities in float32, shape ``(M, N)``.
        """
        query, gallery = self.input_proj(query), self.input_proj(gallery)
        query_encoding = self.posenc(query_positions)
        gallery_encoding = self.posenc(gallery_positions)
        for layer in self.transformers:
            query, gallery = layer(query, gallery, query_encoding, gallery_encoding)
        probabilities: torch.Tensor = self.assignment(query, gallery)
        return probabilities
