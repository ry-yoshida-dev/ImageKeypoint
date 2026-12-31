from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True, eq=False)
class MutualMatches:
    """
    Pairs of keypoints that are each other's best.

    Attributes
    ----------
    query_indices : torch.Tensor
        Keypoints of the query image, shape ``(M,)``.
    gallery_indices : torch.Tensor
        Keypoints of the gallery image, shape ``(M,)``.
    confidences : torch.Tensor
        Confidence of each pair in ``[0, 1]``, shape ``(M,)``.
    """

    query_indices: torch.Tensor
    gallery_indices: torch.Tensor
    confidences: torch.Tensor

    @classmethod
    def from_probabilities(cls, probabilities: torch.Tensor, threshold: float) -> MutualMatches:
        """
        Pick the pairs from a matrix of probabilities.

        Parameters
        ----------
        probabilities : torch.Tensor
            Probability of every pair, shape ``(M, N)``. Neither side may be empty.
        threshold : float
            Probability a pair must exceed.

        Returns
        -------
        MutualMatches
            The pairs, by query index.
        """
        confidences, best_gallery = probabilities.max(dim=1)
        best_query = probabilities.argmax(dim=0)
        query_indices = torch.arange(probabilities.shape[0], device=probabilities.device)
        is_kept = (best_query[best_gallery] == query_indices) & (confidences > threshold)
        return cls(query_indices[is_kept], best_gallery[is_kept], confidences[is_kept])

    @classmethod
    def empty(cls, device: torch.device) -> MutualMatches:
        """
        Build a set of no pairs.

        Parameters
        ----------
        device : torch.device
            Device of the tensors.

        Returns
        -------
        MutualMatches
            The empty set.
        """
        indices = torch.zeros(0, dtype=torch.long, device=device)
        return cls(indices, indices, torch.zeros(0, device=device))
