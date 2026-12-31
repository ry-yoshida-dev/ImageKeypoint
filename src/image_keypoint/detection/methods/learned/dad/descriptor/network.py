"""
The network of DeDoDe's descriptor (Edstedt et al., 2024), as LoMa trains it.

Adapted from https://github.com/davnords/LoMa, MIT License: rewritten for inference with the
names of the published weights.
"""

from __future__ import annotations

import torch
from torch import nn

from ..network import CoarseToFineDecoder, ImageNormalization, VggEncoder
from .model import DedodeModel
from .vision_encoder import VisionEncoder


class DedodeNetwork(nn.Module):
    """Encoder and decoder that give every pixel a descriptor."""

    def __init__(self, model: DedodeModel) -> None:
        """
        Build the layers.

        Parameters
        ----------
        model : DedodeModel
            Network to build.
        """
        super().__init__()
        self.is_input_normalized = model is DedodeModel.LOMA_B64
        self.encoder = (
            VisionEncoder()
            if model.is_transformer_used
            else VggEncoder((1, 1, 2, 2) if model is DedodeModel.LOMA_B64 else (2, 2, 4, 4))
        )
        self.decoder = CoarseToFineDecoder(
            model.dimension, 5, is_output_bicubic=False, is_coarse=model.is_transformer_used
        )

    def forward(self, pixels: torch.Tensor) -> torch.Tensor:
        """
        Describe every pixel.

        Parameters
        ----------
        pixels : torch.Tensor
            RGB values in ``[0, 1]``, shape ``(B, 3, H, W)``.

        Returns
        -------
        torch.Tensor
            Descriptors in float32, shape ``(B, D, H, W)``.
        """
        if self.is_input_normalized:
            pixels = ImageNormalization.imagenet(pixels)
        scales: list[torch.Tensor] = self.encoder(pixels)
        dense: torch.Tensor = self.decoder(scales[::-1])
        return dense
