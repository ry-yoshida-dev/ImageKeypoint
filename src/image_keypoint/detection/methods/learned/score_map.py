from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass(frozen=True, eq=False)
class ScoreMap:
    """
    Score of every pixel being a keypoint, and the peaks picked from it.

    Attributes
    ----------
    scores : torch.Tensor
        Scores in float32, shape ``(H, W)``.
    """

    scores: torch.Tensor

    def local_maxima(self, radius: int) -> torch.Tensor:
        """
        Mark the pixels no neighbour within a radius exceeds.

        Parameters
        ----------
        radius : int
            Half the window size, rounded down.

        Returns
        -------
        torch.Tensor
            Boolean mask, shape ``(H, W)``.
        """
        return self.scores == self.windowed_maximum(self.scores, radius)

    def strongest(self, is_candidate: torch.Tensor, count: int) -> torch.Tensor:
        """
        Pick the highest scores among candidate pixels.

        Parameters
        ----------
        is_candidate : torch.Tensor
            Pixels to choose from, shape ``(H, W)``.
        count : int
            Largest number of pixels to pick.

        Returns
        -------
        torch.Tensor
            Flat indices of the pixels by descending score, shape ``(K,)``.
        """
        candidates = is_candidate.flatten().nonzero()[:, 0]
        kept = min(count, int(candidates.shape[0]))
        return candidates[self.scores.flatten()[candidates].topk(kept).indices]

    def coordinates(self, indices: torch.Tensor) -> torch.Tensor:
        """
        Get the positions of pixels.

        Parameters
        ----------
        indices : torch.Tensor
            Flat indices, shape ``(K,)``.

        Returns
        -------
        torch.Tensor
            ``(x, y)`` per pixel, shape ``(K, 2)``.
        """
        width = self.scores.shape[1]
        columns = indices % width
        rows = torch.div(indices, width, rounding_mode="floor")
        return torch.stack((columns, rows), dim=-1).to(self.scores.dtype)

    def refined_offsets(
        self, indices: torch.Tensor, radius: int, temperature: float
    ) -> torch.Tensor:
        """
        Locate peaks between pixels, as the mean position of a softmax over their window.

        Parameters
        ----------
        indices : torch.Tensor
            Flat indices of the peaks, shape ``(K,)``.
        radius : int
            Half the window size, rounded down.
        temperature : float
            Divisor of the scores in the softmax; lower values stay closer to the peak.

        Returns
        -------
        torch.Tensor
            Offset ``(x, y)`` from each pixel in pixels, shape ``(K, 2)``. Pixels outside
            the map count with a score of zero, as in training.
        """
        steps = torch.arange(-radius, radius + 1, device=self.scores.device)
        rows, columns = torch.meshgrid(steps, steps, indexing="ij")
        padded_width = self.scores.shape[1] + 2 * radius
        padded = F.pad(self.scores, (radius, radius, radius, radius)).flatten()
        centers = self.coordinates(indices).long() + radius
        window = (rows * padded_width + columns).flatten()
        neighbors = (centers[:, 1] * padded_width + centers[:, 0])[:, None] + window[None]
        weights = (padded[neighbors] / temperature).softmax(dim=1)
        offsets = torch.stack((columns.flatten(), rows.flatten()), dim=-1).to(weights.dtype)
        return weights @ offsets

    @staticmethod
    def windowed_maximum(values: torch.Tensor, radius: int) -> torch.Tensor:
        """
        Take the maximum over the window around every pixel.

        Parameters
        ----------
        values : torch.Tensor
            Map, shape ``(H, W)``.
        radius : int
            Half the window size, rounded down.

        Returns
        -------
        torch.Tensor
            Maxima, shape ``(H, W)``.
        """
        pooled = F.max_pool2d(
            values[None, None], kernel_size=2 * radius + 1, stride=1, padding=radius
        )
        return pooled[0, 0]
