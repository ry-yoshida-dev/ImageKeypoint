from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import numpy as np
from array_type import Float32Array

from ..detection import DetectionResult
from ..keypoint_array import KeypointArray
from ..read_only_array import ReadOnlyArray
from ..type_alias import DescriptorArray, Selector
from .geometry import (
    GeometricEstimation,
    GeometricModel,
    GeometricModelFitter,
    RobustEstimator,
)
from .match_array import MatchArray


@dataclass(frozen=True, eq=False)
class MatchedDetections:
    """
    Two detection results and the matches between them.

    The matched coordinates are gathered by fancy-indexing the keypoint columns, so
    every derived quantity, from the raw correspondences to the displacement statistics,
    is one array expression over the whole match set. That gather is cached, because
    almost everything here reads it and an instance is immutable: asking for the
    displacements, their median and a geometric fit gathers the coordinates once
    between them, not three times. The cached arrays are read-only, so a caller cannot
    edit one and leave the others describing the old values.

    Attributes
    ----------
    query : DetectionResult
        Detections in the query image.
    gallery : DetectionResult
        Detections in the gallery image.
    matches : MatchArray
        Matches whose indices address ``query`` and ``gallery``.
    """

    query: DetectionResult
    gallery: DetectionResult
    matches: MatchArray

    def __post_init__(self) -> None:
        self._validate_indices(self.matches.query_indices, len(self.query), "query")
        self._validate_indices(self.matches.gallery_indices, len(self.gallery), "gallery")

    @property
    def query_keypoints(self) -> KeypointArray:
        """
        Query keypoints in match order.

        Returns
        -------
        KeypointArray
            Array of ``M`` keypoints, row ``i`` being the query side of match ``i``.
        """
        return self.query.keypoints.select(self.matches.query_indices)

    @property
    def gallery_keypoints(self) -> KeypointArray:
        """
        Gallery keypoints in match order.

        Returns
        -------
        KeypointArray
            Array of ``M`` keypoints, row ``i`` being the gallery side of match ``i``.
        """
        return self.gallery.keypoints.select(self.matches.gallery_indices)

    @cached_property
    def query_coordinates(self) -> Float32Array:
        """
        Query positions in match order.

        Returns
        -------
        Float32Array
            Array with shape ``(M, 2)``.
        """
        return ReadOnlyArray.view(self.query.keypoints.coordinates[self.matches.query_indices])

    @cached_property
    def gallery_coordinates(self) -> Float32Array:
        """
        Gallery positions in match order.

        Returns
        -------
        Float32Array
            Array with shape ``(M, 2)``.
        """
        return ReadOnlyArray.view(self.gallery.keypoints.coordinates[self.matches.gallery_indices])

    @property
    def query_descriptors(self) -> DescriptorArray:
        """
        Query descriptors in match order.

        Returns
        -------
        DescriptorArray
            Array with shape ``(M, D)``.

        Raises
        ------
        ValueError
            If the query result carries no descriptors.
        """
        if self.query.descriptors is None:
            raise ValueError("the query detection result carries no descriptors")
        return self.query.descriptors[self.matches.query_indices]

    @property
    def gallery_descriptors(self) -> DescriptorArray:
        """
        Gallery descriptors in match order.

        Returns
        -------
        DescriptorArray
            Array with shape ``(M, D)``.

        Raises
        ------
        ValueError
            If the gallery result carries no descriptors.
        """
        if self.gallery.descriptors is None:
            raise ValueError("the gallery detection result carries no descriptors")
        return self.gallery.descriptors[self.matches.gallery_indices]

    @cached_property
    def displacements(self) -> Float32Array:
        """
        Vector from each query keypoint to its gallery keypoint.

        Returns
        -------
        Float32Array
            Array with shape ``(M, 2)`` holding ``(dx, dy)`` per match.
        """
        return ReadOnlyArray.view(self.gallery_coordinates - self.query_coordinates)

    @property
    def displacement_magnitudes(self) -> Float32Array:
        """
        Length of each displacement.

        Returns
        -------
        Float32Array
            Array with shape ``(M,)``.
        """
        displacements = self.displacements
        return np.hypot(displacements[:, 0], displacements[:, 1])

    @property
    def mean_displacement(self) -> Float32Array:
        """
        Average displacement over all matches.

        Returns
        -------
        Float32Array
            Array with shape ``(2,)``, filled with ``nan`` when there are no matches.
        """
        if self.matches.is_empty:
            return np.full(2, np.nan, dtype=np.float32)
        return np.mean(self.displacements, axis=0)

    @property
    def median_displacement(self) -> Float32Array:
        """
        Component-wise median displacement, which resists outliers.

        Returns
        -------
        Float32Array
            Array with shape ``(2,)``, filled with ``nan`` when there are no matches.
        """
        if self.matches.is_empty:
            return np.full(2, np.nan, dtype=np.float32)
        return np.median(self.displacements, axis=0)

    def __len__(self) -> int:
        """
        Return the number of matches.

        Returns
        -------
        int
            Length of ``matches``.
        """
        return self.matches.count

    def select(self, selector: Selector) -> MatchedDetections:
        """
        Take a subset of the matches, keeping both detection results whole.

        Parameters
        ----------
        selector : Selector
            Integer indices in any order, or a boolean mask of length ``M``.

        Returns
        -------
        MatchedDetections
            Detections holding the selected matches.
        """
        return MatchedDetections(
            query=self.query,
            gallery=self.gallery,
            matches=self.matches.select(selector),
        )

    def sorted_by_distance(self) -> MatchedDetections:
        """
        Order the matches from closest to furthest.

        Returns
        -------
        MatchedDetections
            Detections with matches ordered by ascending descriptor distance.
        """
        return MatchedDetections(
            query=self.query,
            gallery=self.gallery,
            matches=self.matches.sorted_by_distance(),
        )

    def top_by_distance(self, count: int) -> MatchedDetections:
        """
        Keep the closest matches.

        Parameters
        ----------
        count : int
            Number of matches to keep.

        Returns
        -------
        MatchedDetections
            Detections holding at most ``count`` matches, ordered by ascending descriptor
            distance.

        Raises
        ------
        ValueError
            If ``count`` is negative.
        """
        return MatchedDetections(
            query=self.query,
            gallery=self.gallery,
            matches=self.matches.top_by_distance(count),
        )

    def estimate_geometry(
        self,
        model: GeometricModel = GeometricModel.FUNDAMENTAL,
        estimator: RobustEstimator = RobustEstimator.MAGSAC,
        threshold: float = 3.0,
    ) -> GeometricEstimation:
        """
        Fit a geometric relation to the matched coordinates.

        Unlike :meth:`filter_outliers` this keeps the fitted matrix, which a homography
        estimate needs in order to be reused for warping.

        Parameters
        ----------
        model : GeometricModel
            Relation to fit.
        estimator : RobustEstimator
            Robust fitting scheme.
        threshold : float
            Reprojection distance in pixels below which a match counts as an inlier.

        Returns
        -------
        GeometricEstimation
            Fitted matrix and inlier mask aligned with ``matches``.

        Raises
        ------
        ValueError
            If there are fewer matches than the model needs.
        RuntimeError
            If no consistent model was found.
        """
        return GeometricModelFitter(
            model=model,
            estimator=estimator,
            threshold=threshold,
        ).estimate(self.query_coordinates, self.gallery_coordinates)

    def filter_outliers(
        self,
        model: GeometricModel = GeometricModel.FUNDAMENTAL,
        estimator: RobustEstimator = RobustEstimator.MAGSAC,
        threshold: float = 3.0,
    ) -> MatchedDetections:
        """
        Drop matches that no single geometric relation can explain.

        Parameters
        ----------
        model : GeometricModel
            Relation to fit.
        estimator : RobustEstimator
            Robust fitting scheme.
        threshold : float
            Reprojection distance in pixels below which a match counts as an inlier.

        Returns
        -------
        MatchedDetections
            Detections holding only the geometric inliers.

        Raises
        ------
        ValueError
            If there are fewer matches than the model needs.
        RuntimeError
            If no consistent model was found.
        """
        estimation = self.estimate_geometry(
            model=model,
            estimator=estimator,
            threshold=threshold,
        )
        return self.select(estimation.is_inlier)

    def __str__(self) -> str:
        """
        Compact single-line summary.

        Returns
        -------
        str
            Detection counts and match count.
        """
        return (
            f"MatchedDetections(query={len(self.query)}, gallery={len(self.gallery)}, "
            f"matches={self.matches.count})"
        )

    @staticmethod
    def _validate_indices(indices: np.ndarray, limit: int, side: str) -> None:
        """
        Check that match indices address existing keypoints.

        Parameters
        ----------
        indices : np.ndarray
            Index column with shape ``(M,)``.
        limit : int
            Number of keypoints on that side.
        side : str
            ``"query"`` or ``"gallery"``, used in the error message.

        Raises
        ------
        ValueError
            If any index falls outside ``[0, limit)``.
        """
        if indices.shape[0] == 0:
            return
        smallest = int(np.min(indices))
        largest = int(np.max(indices))
        if smallest < 0 or largest >= limit:
            raise ValueError(
                f"{side} match indices must lie in [0, {limit}), got range [{smallest}, {largest}]"
            )
