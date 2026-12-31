"""
The network of DaD (Edstedt et al., 2025).

Adapted from https://github.com/Parskatt/dad, MIT License: rewritten for inference with the
names of the published weights.
"""

from __future__ import annotations

import torch
from torch import nn

from .coarse_to_fine_decoder import CoarseToFineDecoder
from .image_normalization import ImageNormalization
from .vgg_encoder import VggEncoder


class DadNetwork(nn.Module):
    """VGG-11 encoder and a decoder that gives every pixel one logit."""

    def __init__(self) -> None:
        super().__init__()
        self.encoder = VggEncoder((1, 1, 2, 2))
        self.decoder = CoarseToFineDecoder(1, 3, is_output_bicubic=True, is_coarse=False)

    def forward(self, pixels: torch.Tensor) -> torch.Tensor:
        """
        Score every pixel of one image.

        Parameters
        ----------
        pixels : torch.Tensor
            RGB values in ``[0, 1]``, shape ``(1, 3, H, W)``, both sides multiples of 8.

        Returns
        -------
        torch.Tensor
            Logits in float32, shape ``(H, W)``.
        """
        scales: list[torch.Tensor] = self.encoder(ImageNormalization.imagenet(pixels))
        logits: torch.Tensor = self.decoder(scales[::-1])
        return logits[0, 0]
