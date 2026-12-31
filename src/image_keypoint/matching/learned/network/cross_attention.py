from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from .feed_forward import FeedForward


class CrossAttention(nn.Module):
    """Attention between two images, whose keypoints share one projection for both roles."""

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
        self.to_qk = nn.Linear(dimension, dimension)
        self.to_v = nn.Linear(dimension, dimension)
        self.to_out = nn.Linear(dimension, dimension)
        self.ffn = FeedForward(dimension)

    def forward(
        self, query: torch.Tensor, gallery: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Update the features of both images from each other.

        Parameters
        ----------
        query : torch.Tensor
            Shape ``(B, M, D)``.
        gallery : torch.Tensor
            Shape ``(B, N, D)``.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor]
            Updated features of the same shapes.
        """
        query_keys = self._split(self.to_qk(query))
        gallery_keys = self._split(self.to_qk(gallery))
        to_query = F.scaled_dot_product_attention(
            query_keys, gallery_keys, self._split(self.to_v(gallery))
        )
        to_gallery = F.scaled_dot_product_attention(
            gallery_keys, query_keys, self._split(self.to_v(query))
        )
        return (
            self.ffn.merge(query, self.to_out(to_query.transpose(1, 2).flatten(start_dim=2))),
            self.ffn.merge(gallery, self.to_out(to_gallery.transpose(1, 2).flatten(start_dim=2))),
        )

    def _split(self, features: torch.Tensor) -> torch.Tensor:
        return features.reshape(*features.shape[:2], self.head_count, -1).transpose(1, 2)
