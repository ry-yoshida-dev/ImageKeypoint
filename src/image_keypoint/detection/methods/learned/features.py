from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True, eq=False)
class NetworkFeatures:
    """
    Keypoints a network found, in the pixels of its own input.

    Attributes
    ----------
    coordinates : torch.Tensor
        ``(x, y)`` per keypoint with pixel centres at integers, shape ``(K, 2)``.
    scores : torch.Tensor
        Score per keypoint, shape ``(K,)``.
    descriptors : torch.Tensor | None
        Descriptor per keypoint, shape ``(K, D)``, or ``None`` when there are none.
    """

    coordinates: torch.Tensor
    scores: torch.Tensor
    descriptors: torch.Tensor | None
