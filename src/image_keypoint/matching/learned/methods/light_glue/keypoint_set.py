from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True, eq=False)
class KeypointSet:
    """
    The keypoints of one image still in play, as LightGlue drops some between its layers.

    Attributes
    ----------
    features : torch.Tensor
        Shape ``(1, N, D)``.
    encoding : torch.Tensor
        Position encoding, shape ``(2, 1, 1, N, H)``.
    indices : torch.Tensor
        Row of each keypoint in the original set, shape ``(N,)``.
    """

    features: torch.Tensor
    encoding: torch.Tensor
    indices: torch.Tensor

    @property
    def count(self) -> int:
        """
        Number of keypoints left.

        Returns
        -------
        int
            Length of ``indices``.
        """
        return int(self.indices.shape[0])

    def select(self, is_kept: torch.Tensor) -> KeypointSet:
        """
        Drop keypoints.

        Parameters
        ----------
        is_kept : torch.Tensor
            Boolean mask, shape ``(N,)``.

        Returns
        -------
        KeypointSet
            The keypoints kept.
        """
        rows = is_kept.nonzero()[:, 0]
        return KeypointSet(
            features=self.features[:, rows],
            encoding=self.encoding[..., rows, :],
            indices=self.indices[rows],
        )
