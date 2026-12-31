"""
The network of ALIKED (Zhao et al., 2023).

Adapted from https://github.com/Shiaoming/ALIKED, BSD-3-Clause: rewritten for inference with
the names of the published weights.
"""

from __future__ import annotations

from typing import ClassVar

import torch
import torch.nn.functional as F
from torch import nn

from ..model import AlikedModel
from .convolution_block import ConvolutionBlock
from .descriptor_head import DescriptorHead


class AlikedNetwork(nn.Module):
    """Backbone of four scales, a score per pixel, and descriptors for chosen keypoints."""

    SIZE_DIVISOR: ClassVar[int] = 32

    def __init__(self, model: AlikedModel) -> None:
        """
        Build the layers.

        Parameters
        ----------
        model : AlikedModel
            Network to build.
        """
        super().__init__()
        first, second, third, fourth = model.stage_dimensions
        dimension = model.descriptor_dimension
        self.block1 = ConvolutionBlock(3, first, is_residual=False, is_deformable=False)
        self.block2 = ConvolutionBlock(first, second, is_residual=True, is_deformable=False)
        self.block3 = ConvolutionBlock(second, third, is_residual=True, is_deformable=True)
        self.block4 = ConvolutionBlock(third, fourth, is_residual=True, is_deformable=True)
        self.conv1 = nn.Conv2d(first, dimension // 4, 1, bias=False)
        self.conv2 = nn.Conv2d(second, dimension // 4, 1, bias=False)
        self.conv3 = nn.Conv2d(third, dimension // 4, 1, bias=False)
        self.conv4 = nn.Conv2d(fourth, dimension // 4, 1, bias=False)
        self.score_head = nn.Sequential(
            nn.Conv2d(dimension, 8, 1, bias=False),
            nn.SELU(),
            nn.Conv2d(8, 4, 3, padding=1, bias=False),
            nn.SELU(),
            nn.Conv2d(4, 4, 3, padding=1, bias=False),
            nn.SELU(),
            nn.Conv2d(4, 1, 3, padding=1, bias=False),
        )
        self.desc_head = DescriptorHead(dimension, model.sample_count)

    def forward(self, pixels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Score every pixel of one image and compute its features.

        Parameters
        ----------
        pixels : torch.Tensor
            RGB values in ``[0, 1]``, shape ``(1, 3, H, W)``.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor]
            Scores in ``[0, 1]``, shape ``(H, W)``, and features for `describe`, shape
            ``(D, H, W)``.
        """
        height, width = pixels.shape[-2:]
        missing_rows, missing_columns = -height % self.SIZE_DIVISOR, -width % self.SIZE_DIVISOR
        top, left = missing_rows // 2, missing_columns // 2
        padded = F.pad(
            pixels,
            (left, missing_columns - left, top, missing_rows - top),
            mode="replicate",
        )
        stage1: torch.Tensor = self.block1(padded)
        stage2: torch.Tensor = self.block2(F.avg_pool2d(stage1, 2))
        stage3: torch.Tensor = self.block3(F.avg_pool2d(stage2, 4))
        stage4: torch.Tensor = self.block4(F.avg_pool2d(stage3, 4))
        features = torch.cat(
            (
                F.selu(self.conv1(stage1)),
                self._upsampled(self.conv2(stage2), 2),
                self._upsampled(self.conv3(stage3), 8),
                self._upsampled(self.conv4(stage4), 32),
            ),
            dim=1,
        )
        scores = torch.sigmoid(self.score_head(features))
        rows, columns = slice(top, top + height), slice(left, left + width)
        return scores[0, 0, rows, columns], F.normalize(features, dim=1)[0, :, rows, columns]

    def describe(self, features: torch.Tensor, coordinates: torch.Tensor) -> torch.Tensor:
        """
        Describe keypoints.

        Parameters
        ----------
        features : torch.Tensor
            Features from `forward`, shape ``(D, H, W)``.
        coordinates : torch.Tensor
            ``(x, y)`` with pixel centres at integers, shape ``(K, 2)``.

        Returns
        -------
        torch.Tensor
            Descriptors of unit length, shape ``(K, D)``.
        """
        descriptors: torch.Tensor = self.desc_head(features, coordinates)
        return descriptors

    @staticmethod
    def _upsampled(features: torch.Tensor, factor: int) -> torch.Tensor:
        return F.interpolate(
            F.selu(features), scale_factor=factor, mode="bilinear", align_corners=True
        )
