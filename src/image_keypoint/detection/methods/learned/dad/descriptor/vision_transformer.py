"""
The DINOv2 ViT-L/14 encoder (Oquab et al., 2023).

Adapted from https://github.com/facebookresearch/dinov2, Apache-2.0: rewritten for inference
with the names of the published weights.
"""

from __future__ import annotations

from typing import ClassVar

import torch
import torch.nn.functional as F
from torch import nn

from .transformer_block import TransformerBlock


class VisionTransformer(nn.Module):
    """Transformer over patches of 14 x 14 pixels, read as a feature map."""

    PATCH_SIZE: ClassVar[int] = 14
    DIMENSION: ClassVar[int] = 1024
    TRAINED_GRID_SIZE: ClassVar[int] = 37

    def __init__(self) -> None:
        super().__init__()
        dimension = self.DIMENSION
        self.patch_embed = nn.ModuleDict(
            {"proj": nn.Conv2d(3, dimension, self.PATCH_SIZE, stride=self.PATCH_SIZE)}
        )
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dimension))
        self.pos_embed = nn.Parameter(torch.zeros(1, self.TRAINED_GRID_SIZE**2 + 1, dimension))
        # Only used in training, and part of the published weights.
        self.mask_token = nn.Parameter(torch.zeros(1, dimension))
        self.blocks = nn.ModuleList(TransformerBlock(dimension, 16) for _ in range(24))
        self.norm = nn.LayerNorm(dimension, eps=1e-6)

    def forward(self, pixels: torch.Tensor) -> torch.Tensor:
        """
        Encode an image.

        Parameters
        ----------
        pixels : torch.Tensor
            Image, shape ``(B, 3, H, W)``, both sides multiples of 14.

        Returns
        -------
        torch.Tensor
            Shape ``(B, 1024, H / 14, W / 14)``.
        """
        patches: torch.Tensor = self.patch_embed["proj"](pixels)
        rows, columns = patches.shape[-2:]
        tokens = torch.cat(
            (
                self.cls_token.expand(patches.shape[0], -1, -1),
                patches.flatten(start_dim=2).transpose(1, 2),
            ),
            dim=1,
        )
        tokens = tokens + self._position_embedding(rows, columns).to(tokens.dtype)
        for block in self.blocks:
            tokens = block(tokens)
        normalized: torch.Tensor = self.norm(tokens)
        return normalized[:, 1:].transpose(1, 2).reshape(-1, self.DIMENSION, rows, columns)

    def _position_embedding(self, rows: int, columns: int) -> torch.Tensor:
        """
        Resize the trained position embedding to a grid of patches.

        Parameters
        ----------
        rows : int
            Patches along the height.
        columns : int
            Patches along the width.

        Returns
        -------
        torch.Tensor
            Shape ``(1, 1 + rows * columns, 1024)``.
        """
        side = self.TRAINED_GRID_SIZE
        if (rows, columns) == (side, side):
            return self.pos_embed
        embedding = self.pos_embed.float()
        grid = embedding[:, 1:].transpose(1, 2).reshape(1, self.DIMENSION, side, side)
        # DINOv2 adds 0.1 to the target size and samples at that scale, so its weights expect it.
        resized = F.interpolate(
            grid, scale_factor=((rows + 0.1) / side, (columns + 0.1) / side), mode="bicubic"
        )
        return torch.cat((embedding[:, :1], resized.flatten(start_dim=2).transpose(1, 2)), dim=1)
