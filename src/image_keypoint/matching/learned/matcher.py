from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import torch
from inference_engine import TorchDevicePlacement

from ...descriptor import DescriptorKind
from ...detection import DetectionResult
from ..match_array import MatchArray
from ..matched_detections import MatchedDetections
from .image_features import ImageFeatures
from .network import MutualMatches
from .parameter import LearnedMatchingParameters


@dataclass(repr=False, eq=False)
class LearnedMatcher[ParametersT: LearnedMatchingParameters](ABC):
    """
    Base class of the matchers that are neural networks.

    It checks that the detections are what the weights were trained on, runs the subclass
    without gradients, and returns the same result type as `KeypointMatcher`, so geometry
    and drawing work alike. A network states a confidence rather than a distance; it is
    stored as ``1 - confidence``, which keeps smaller better.

    Attributes
    ----------
    parameters : ParametersT
        Configuration of this matcher.
    placement : TorchDevicePlacement
        Device and precision the network runs in, chosen during initialisation.
    """

    parameters: ParametersT
    placement: TorchDevicePlacement = field(init=False)

    def __post_init__(self) -> None:
        self.placement = TorchDevicePlacement(self.parameters.device, self.parameters.precision)

    def match(self, query: DetectionResult, gallery: DetectionResult) -> MatchedDetections:
        """
        Match two detection results.

        Parameters
        ----------
        query : DetectionResult
            Detections in the query image, by ``parameters.detection_method``.
        gallery : DetectionResult
            Detections in the gallery image, by the same method.

        Returns
        -------
        MatchedDetections
            Both detection results and the matches between them, the most confident first.
            ``matches.distances`` holds ``1 - confidence``. The match set is empty when
            either side detected nothing.

        Raises
        ------
        ValueError
            If a result comes from another method, has no descriptors or descriptors of
            another length, or does not say how large its image is.
        """
        self._validate_side(query, "query")
        self._validate_side(gallery, "gallery")
        if query.is_empty or gallery.is_empty:
            return MatchedDetections(query=query, gallery=gallery, matches=MatchArray.empty())
        with torch.inference_mode():
            found = self._match_features(
                ImageFeatures.from_detection(query, self.placement),
                ImageFeatures.from_detection(gallery, self.placement),
            )
            matches = MatchArray(
                query_indices=found.query_indices.int().cpu().numpy(),
                gallery_indices=found.gallery_indices.int().cpu().numpy(),
                distances=(1.0 - found.confidences.float()).cpu().numpy(),
            )
        return MatchedDetections(query=query, gallery=gallery, matches=matches.sorted_by_distance())

    @abstractmethod
    def _match_features(self, query: ImageFeatures, gallery: ImageFeatures) -> MutualMatches:
        """
        Run the network.

        Parameters
        ----------
        query : ImageFeatures
            Keypoints of the query image, at least one.
        gallery : ImageFeatures
            Keypoints of the gallery image, at least one.

        Returns
        -------
        MutualMatches
            Matches above ``parameters.confidence_threshold``.
        """

    def _validate_side(self, result: DetectionResult, side: str) -> None:
        """
        Check that one side of a pair is what the weights were trained on.

        Parameters
        ----------
        result : DetectionResult
            Detection result to check.
        side : str
            ``"query"`` or ``"gallery"``, used in the error message.

        Raises
        ------
        ValueError
            If it is not.
        """
        expected = self.parameters.detection_method
        if result.method is not expected:
            raise ValueError(
                f"the {side} detection result comes from {result.method.value} but this matcher "
                f"was trained on {expected.value}"
            )
        if result.is_empty:
            return
        if result.descriptor_kind is not DescriptorKind.FLOAT:
            raise ValueError(f"the {side} detection result carries no real-valued descriptors")
        dimension = self.parameters.descriptor_dimension
        if result.descriptor_dimension != dimension:
            raise ValueError(
                f"the {side} descriptors have {result.descriptor_dimension} dimensions but this "
                f"matcher was trained on {dimension}"
            )
        if result.image_shape is None:
            raise ValueError(
                f"the {side} detection result has no image_shape, which this matcher needs"
            )

    def __str__(self) -> str:
        """
        Compact single-line summary.

        Returns
        -------
        str
            Matcher class, device and precision.
        """
        return (
            f"{type(self).__name__}(device={self.placement.device}, "
            f"precision={self.placement.precision.value})"
        )
