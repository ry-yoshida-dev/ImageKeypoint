"""
The layer LightGlue (Lindenberger, Sarlin and Pollefeys, 2023) and LoMa are built of.

Adapted from https://github.com/cvg/LightGlue, Apache-2.0: rewritten for inference with the
names of the published weights.
"""

from __future__ import annotations

import torch
from torch import nn

from .cross_attention import CrossAttention
from .self_attention import SelfAttention


class AttentionLayer(nn.Module):
    """Self-attention in each image, then cross-attention between them."""

    def __init__(self, dimension: int, head_count: int) -> None:
        """
        Build the layers.

        Parameters
        ----------
        dimension : int
            Channels of the features.
        head_count : int
            Attention heads.
        """
        super().__init__()
        self.self_attn = SelfAttention(dimension, head_count)
        self.cross_attn = CrossAttention(dimension, head_count)

    def forward(
        self,
        query: torch.Tensor,
        gallery: torch.Tensor,
        query_encoding: torch.Tensor,
        gallery_encoding: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Update the features of both images.

        Parameters
        ----------
        query : torch.Tensor
            Shape ``(B, M, D)``.
        gallery : torch.Tensor
            Shape ``(B, N, D)``.
        query_encoding : torch.Tensor
            Position encoding of the query keypoints.
        gallery_encoding : torch.Tensor
            Position encoding of the gallery keypoints.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor]
            Updated features of the same shapes.
        """
        updated: tuple[torch.Tensor, torch.Tensor] = self.cross_attn(
            self.self_attn(query, query_encoding), self.self_attn(gallery, gallery_encoding)
        )
        return updated
