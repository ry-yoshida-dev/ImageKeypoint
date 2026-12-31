from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torch import nn

from .convolutional_refiner import ConvolutionalRefiner


class CoarseToFineDecoder(nn.Module):
    """
    Predicts a dense map at the coarsest scale and corrects it at every finer one.

    Each scale also passes context channels on to the next.
    """

    def __init__(
        self, output_dimension: int, block_count: int, *, is_output_bicubic: bool, is_coarse: bool
    ) -> None:
        """
        Build the layers.

        Parameters
        ----------
        output_dimension : int
            Channels of the dense map.
        block_count : int
            Depthwise blocks per scale.
        is_output_bicubic : bool
            Whether the map is enlarged by bicubic interpolation, otherwise bilinear.
        is_coarse : bool
            Whether a scale of 1/14 with 1024 channels comes before the four of `VggEncoder`.
        """
        super().__init__()
        self.output_dimension = output_dimension
        self.interpolation_mode = "bicubic" if is_output_bicubic else "bilinear"
        coarse_context = 512 if is_coarse else 0
        # Named after their stride, as in the published weights, and ordered coarse to fine.
        stages = {
            "8": (512 + coarse_context, 512, 256),
            "4": (256 + 256, 256, 128),
            "2": (128 + 128, 64, 32),
            "1": (64 + 32, 32, 1),
        }
        if is_coarse:
            stages = {"14": (1024, 768, coarse_context), **stages}
        self.layers = nn.ModuleDict(
            {
                name: ConvolutionalRefiner(
                    input_dimension, hidden_dimension, context + output_dimension, block_count
                )
                for name, (input_dimension, hidden_dimension, context) in stages.items()
            }
        )

    def forward(self, scales: Sequence[torch.Tensor]) -> torch.Tensor:
        """
        Decode features into a dense map.

        Parameters
        ----------
        scales : Sequence[torch.Tensor]
            Features from the coarsest scale to the finest, one per stage.

        Returns
        -------
        torch.Tensor
            Dense map in float32, shape ``(B, output_dimension, H, W)`` of the finest scale.
        """
        first = scales[0]
        shape = (first.shape[0], self.output_dimension, first.shape[-2], first.shape[-1])
        output = torch.zeros(shape, device=first.device)
        context = first[:, :0]
        for features, refiner in zip(scales, self.layers.values(), strict=True):
            size = features.shape[-2:]
            if output.shape[-2:] != size:
                output = F.interpolate(
                    output, size=size, mode=self.interpolation_mode, align_corners=False
                )
                context = F.interpolate(
                    context.float(), size=size, mode="bilinear", align_corners=False
                ).to(features.dtype)
            refined: torch.Tensor = refiner(torch.cat((features, context), dim=1))
            output += refined[:, : self.output_dimension]
            context = refined[:, self.output_dimension :]
        return output
