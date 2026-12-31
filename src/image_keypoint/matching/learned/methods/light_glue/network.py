"""
The matching network of LightGlue (Lindenberger, Sarlin and Pollefeys, 2023).

Adapted from https://github.com/cvg/LightGlue, Apache-2.0: rewritten for inference on one pair
with the names of the published weights.
"""

from __future__ import annotations

import math
from typing import ClassVar

import torch
from torch import nn

from ...network import AttentionLayer, MatchAssignment, MutualMatches, PositionEncoding
from .keypoint_set import KeypointSet
from .token_confidence import TokenConfidence


class LightGlueNetwork(nn.Module):
    """Up to nine attention layers, ended early and thinned out when the pair is easy."""

    LAYER_COUNT: ClassVar[int] = 9
    DIMENSION: ClassVar[int] = 256
    HEAD_COUNT: ClassVar[int] = 4
    CUDA_PRUNING_MINIMUM: ClassVar[int] = 1536

    def __init__(
        self,
        descriptor_dimension: int,
        position_dimension: int,
        *,
        stopping_confidence: float | None,
        pruning_confidence: float | None,
    ) -> None:
        """
        Build the layers.

        Parameters
        ----------
        descriptor_dimension : int
            Length of the descriptors.
        position_dimension : int
            Numbers that describe a position: two, or four with size and orientation.
        stopping_confidence : float | None
            Share of settled keypoints at which to stop, or ``None``.
        pruning_confidence : float | None
            Confidence of having no match at which to drop a keypoint, or ``None``.
        """
        super().__init__()
        self.stopping_confidence = stopping_confidence
        self.pruning_confidence = pruning_confidence
        self.input_proj = nn.Linear(descriptor_dimension, self.DIMENSION)
        self.posenc = PositionEncoding(position_dimension, self.DIMENSION // self.HEAD_COUNT)
        self.transformers = nn.ModuleList(
            AttentionLayer(self.DIMENSION, self.HEAD_COUNT) for _ in range(self.LAYER_COUNT)
        )
        self.log_assignment = nn.ModuleList(
            MatchAssignment(self.DIMENSION) for _ in range(self.LAYER_COUNT)
        )
        self.token_confidence = nn.ModuleList(
            TokenConfidence(self.DIMENSION) for _ in range(self.LAYER_COUNT - 1)
        )

    def forward(
        self,
        query_descriptors: torch.Tensor,
        gallery_descriptors: torch.Tensor,
        query_positions: torch.Tensor,
        gallery_positions: torch.Tensor,
        threshold: float,
    ) -> MutualMatches:
        """
        Match the keypoints of two images.

        Parameters
        ----------
        query_descriptors : torch.Tensor
            Shape ``(1, M, D)``.
        gallery_descriptors : torch.Tensor
            Shape ``(1, N, D)``.
        query_positions : torch.Tensor
            Shape ``(1, M, position_dimension)``.
        gallery_positions : torch.Tensor
            Shape ``(1, N, position_dimension)``.
        threshold : float
            Confidence a match must exceed.

        Returns
        -------
        MutualMatches
            The matches, as rows of the inputs.
        """
        query = self._keypoint_set(query_descriptors, query_positions)
        gallery = self._keypoint_set(gallery_descriptors, gallery_positions)
        total = query.count + gallery.count
        assignment = self.log_assignment[-1]
        for index, layer in enumerate(self.transformers):
            query_features, gallery_features = layer(
                query.features, gallery.features, query.encoding, gallery.encoding
            )
            query = KeypointSet(query_features, query.encoding, query.indices)
            gallery = KeypointSet(gallery_features, gallery.encoding, gallery.indices)
            if index == self.LAYER_COUNT - 1:
                break
            settled = self._settled_threshold(index)
            query_confidences: torch.Tensor | None = None
            gallery_confidences: torch.Tensor | None = None
            if self.stopping_confidence is not None:
                confidences: torch.Tensor = self.token_confidence[index](
                    torch.cat((query.features, gallery.features), dim=1)
                )
                unsettled_count = int(torch.count_nonzero(confidences < settled))
                if 1.0 - unsettled_count / total > self.stopping_confidence:
                    assignment = self.log_assignment[index]
                    break
                query_confidences = confidences[: query.count]
                gallery_confidences = confidences[query.count :]
            query = self._pruned(query, query_confidences, index)
            gallery = self._pruned(gallery, gallery_confidences, index)
            if query.count == 0 or gallery.count == 0:
                return MutualMatches.empty(query.indices.device)
        return self._matches(assignment, query, gallery, threshold)

    def _keypoint_set(self, descriptors: torch.Tensor, positions: torch.Tensor) -> KeypointSet:
        return KeypointSet(
            features=self.input_proj(descriptors),
            encoding=self.posenc(positions),
            indices=torch.arange(descriptors.shape[1], device=descriptors.device),
        )

    def _settled_threshold(self, index: int) -> float:
        """
        Get the confidence from which a keypoint counts as settled after a layer.

        Parameters
        ----------
        index : int
            Layer.

        Returns
        -------
        float
            From 0.9 after the first layer down to about 0.8.
        """
        return 0.8 + 0.1 * math.exp(-4.0 * index / self.LAYER_COUNT)

    def _pruned(
        self, keypoints: KeypointSet, confidences: torch.Tensor | None, index: int
    ) -> KeypointSet:
        """
        Drop the keypoints that are settled and have no match.

        Parameters
        ----------
        keypoints : KeypointSet
            Keypoints of one image.
        confidences : torch.Tensor | None
            Confidence of each being settled, or ``None`` when it is not computed.
        index : int
            Layer that was just run.

        Returns
        -------
        KeypointSet
            The keypoints kept. On CUDA small sets are kept whole, as attention over them
            costs less than dropping.
        """
        is_on_cuda = keypoints.features.device.type == "cuda"
        minimum = self.CUDA_PRUNING_MINIMUM if is_on_cuda else 0
        if self.pruning_confidence is None or keypoints.count <= minimum:
            return keypoints
        assignment = self.log_assignment[index]
        assert isinstance(assignment, MatchAssignment)
        is_kept = assignment.matchabilities(keypoints.features) > 1.0 - self.pruning_confidence
        if confidences is not None:
            is_kept |= confidences <= self._settled_threshold(index)
        return keypoints.select(is_kept)

    @staticmethod
    def _matches(
        assignment: nn.Module, query: KeypointSet, gallery: KeypointSet, threshold: float
    ) -> MutualMatches:
        """
        Read the matches from the final features.

        Parameters
        ----------
        assignment : nn.Module
            Assignment of the last layer run.
        query : KeypointSet
            Keypoints of the query image.
        gallery : KeypointSet
            Keypoints of the gallery image.
        threshold : float
            Confidence a match must exceed.

        Returns
        -------
        MutualMatches
            The matches, as rows of the original sets.
        """
        assert isinstance(assignment, MatchAssignment)
        probabilities: torch.Tensor = assignment(query.features, gallery.features)
        probabilities = probabilities * assignment.matchabilities(query.features)[:, None]
        probabilities = probabilities * assignment.matchabilities(gallery.features)[None]
        found = MutualMatches.from_probabilities(probabilities, threshold)
        return MutualMatches(
            query.indices[found.query_indices],
            gallery.indices[found.gallery_indices],
            found.confidences,
        )
