from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class DescriptorHead(nn.Module):
    """
    Sparse deformable descriptor head.

    From the 3 x 3 features around a keypoint it predicts where to sample, and mixes the
    features sampled there into one descriptor.
    """

    def __init__(self, dimension: int, sample_count: int) -> None:
        """
        Build the layers.

        Parameters
        ----------
        dimension : int
            Channels of the features and length of the descriptors.
        sample_count : int
            Number of positions sampled per keypoint.
        """
        super().__init__()
        self.sample_count = sample_count
        self.offset_conv = nn.Sequential(
            nn.Conv2d(dimension, 2 * sample_count, kernel_size=3),
            nn.SELU(),
            nn.Conv2d(2 * sample_count, 2 * sample_count, kernel_size=1),
        )
        self.sf_conv = nn.Conv2d(dimension, dimension, kernel_size=1, bias=False)
        self.agg_weights = nn.Parameter(torch.zeros(sample_count, dimension, dimension))

    def forward(self, features: torch.Tensor, coordinates: torch.Tensor) -> torch.Tensor:
        """
        Describe keypoints.

        Parameters
        ----------
        features : torch.Tensor
            Dense features, shape ``(D, H, W)``.
        coordinates : torch.Tensor
            ``(x, y)`` with pixel centres at integers, shape ``(K, 2)``.

        Returns
        -------
        torch.Tensor
            Descriptors of unit length, shape ``(K, D)``.
        """
        height, width = features.shape[-2:]
        count = coordinates.shape[0]
        if count == 0:
            return features.new_zeros((0, features.shape[0]))
        limit = max(height, width) / 4.0
        offsets: torch.Tensor = self.offset_conv(self._patches(features, coordinates))
        offsets = offsets.clamp(-limit, limit).view(count, 2, self.sample_count).transpose(1, 2)
        positions = coordinates[:, None] + offsets.to(coordinates.dtype)
        grid = positions / coordinates.new_tensor([width - 1, height - 1]) * 2 - 1
        sampled = F.grid_sample(
            features[None], grid[None].to(features.dtype), mode="bilinear", align_corners=True
        )
        mixed = F.selu(self.sf_conv(sampled))[0]
        return F.normalize(torch.einsum("dkp,pde->ke", mixed, self.agg_weights).float(), dim=-1)

    @staticmethod
    def _patches(features: torch.Tensor, coordinates: torch.Tensor) -> torch.Tensor:
        """
        Cut the 3 x 3 features around keypoints.

        Parameters
        ----------
        features : torch.Tensor
            Dense features, shape ``(D, H, W)``.
        coordinates : torch.Tensor
            Positions, rounded down to pixels, shape ``(K, 2)``.

        Returns
        -------
        torch.Tensor
            Shape ``(K, D, 3, 3)``. Patches are moved inside at the border.
        """
        height, width = features.shape[-2:]
        # Truncated twice, as in training: to a pixel, then to the corner half a pixel off.
        corners = (coordinates.long() - 0.5).long()
        steps = torch.arange(3, device=features.device)
        columns = corners[:, 0].clamp(0, width - 4)[:, None, None] + steps[None, None, :]
        rows = corners[:, 1].clamp(0, height - 4)[:, None, None] + steps[None, :, None]
        return features[:, rows, columns].transpose(0, 1)
