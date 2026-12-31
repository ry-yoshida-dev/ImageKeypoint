from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from .feed_forward import FeedForward
from .position_encoding import PositionEncoding


class SelfAttention(nn.Module):
    """Attention among the keypoints of one image, aware of their relative positions."""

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
        self.head_count = head_count
        self.Wqkv = nn.Linear(dimension, 3 * dimension)
        self.out_proj = nn.Linear(dimension, dimension)
        self.ffn = FeedForward(dimension)

    def forward(self, features: torch.Tensor, encoding: torch.Tensor) -> torch.Tensor:
        """
        Update the features of one image.

        Parameters
        ----------
        features : torch.Tensor
            Shape ``(B, N, D)``.
        encoding : torch.Tensor
            Output of `PositionEncoding`.

        Returns
        -------
        torch.Tensor
            Shape ``(B, N, D)``.
        """
        joined: torch.Tensor = self.Wqkv(features)
        # The published weights interleave query, key and value channel by channel.
        joined = joined.reshape(*features.shape[:2], self.head_count, -1, 3).transpose(1, 2)
        query, key, value = joined.unbind(dim=-1)
        attended = F.scaled_dot_product_attention(
            PositionEncoding.rotate(encoding, query),
            PositionEncoding.rotate(encoding, key),
            value.contiguous(),
        )
        return self.ffn.merge(
            features, self.out_proj(attended.transpose(1, 2).flatten(start_dim=2))
        )
