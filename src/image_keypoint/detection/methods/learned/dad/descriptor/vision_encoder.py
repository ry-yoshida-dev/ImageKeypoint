from __future__ import annotations

import torch
from torch import nn

from ..network import VggEncoder
from .vision_transformer import VisionTransformer


class VisionEncoder(nn.Module):
    """VGG-19 for the fine scales and DINOv2 ViT-L for the coarsest."""

    def __init__(self) -> None:
        super().__init__()
        self.vgg = VggEncoder((2, 2, 4, 4))
        # One level deeper than needed, as in the published weights.
        self.frozen_dinov2 = nn.ModuleDict({"dinov2_vitl14": VisionTransformer()})

    def forward(self, pixels: torch.Tensor) -> list[torch.Tensor]:
        """
        Compute features at five scales.

        Parameters
        ----------
        pixels : torch.Tensor
            Image, shape ``(B, 3, H, W)``, both sides multiples of 56.

        Returns
        -------
        list[torch.Tensor]
            The scales of `VggEncoder`, then 1024 channels at a scale of 1/14.
        """
        scales: list[torch.Tensor] = self.vgg(pixels)
        coarse: torch.Tensor = self.frozen_dinov2["dinov2_vitl14"](pixels)
        return [*scales, coarse]
