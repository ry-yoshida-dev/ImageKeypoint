from __future__ import annotations

from dataclasses import dataclass, field

from ..descriptor import DescriptorKind, DistanceMetric
from .backend import MatchBackend
from .backends import (
    DEFAULT_BLOCK_SIZE,
    BruteForceKnnSearch,
    FlannKnnSearch,
    KnnSearch,
    NumpyKnnSearch,
)
from .cross_check_method import CrossCheckMethod
from .flann_parameter import FlannParameters
from .knn_match_array import MINIMUM_RATIO_TEST_NEIGHBORS, SINGLE_NEIGHBOR


@dataclass(frozen=True)
class MatchingParameters:
    """
    Full configuration of a matching run.

    The descriptor kind is stated once and everything else follows from it: the distance
    metric, the dtype descriptors are cast to, and the FLANN index type. A pipeline that
    already has a :class:`DetectionMethod` can read the kind from
    ``method.descriptor_kind``.

    Attributes
    ----------
    descriptor_kind : DescriptorKind
        Family of the descriptors being matched. Must be matchable.
    backend : MatchBackend
        Search strategy.
    neighbor_count : int
        Number of nearest neighbours retrieved per query descriptor. The ratio test
        needs at least two. This is what :meth:`KeypointMatcher.search_neighbors`
        returns; the matching pipeline itself retrieves only what it reads, which
        :attr:`required_neighbor_count` states.
    is_ratio_test_enabled : bool
        Whether to keep only matches whose nearest neighbour is distinctly closer than
        the second nearest.
    ratio_threshold : float
        Ratio a match must beat when the ratio test is enabled, in ``(0, 1)``.
    is_cross_check_enabled : bool
        Whether to keep only matches that are closest from both sides, applied after
        the ratio test. This runs a second, gallery-to-query search, so it costs
        roughly as much again as the forward pass.
    cross_check_method : CrossCheckMethod
        How the gallery-to-query pass agrees with a match when the cross check is
        enabled: as the nearest neighbour, or also by the ratio test.
    max_distance : float | None
        Optional upper bound on descriptor distance, applied last.
    block_size : int
        Query descriptors handled per slice by the NumPy backend.
    flann_parameters : FlannParameters
        Index and search settings for the FLANN backend.
    """

    descriptor_kind: DescriptorKind
    backend: MatchBackend = MatchBackend.BRUTE_FORCE
    neighbor_count: int = 2
    is_ratio_test_enabled: bool = True
    ratio_threshold: float = 0.75
    is_cross_check_enabled: bool = False
    cross_check_method: CrossCheckMethod = CrossCheckMethod.MUTUAL_NEAREST
    max_distance: float | None = None
    block_size: int = DEFAULT_BLOCK_SIZE
    flann_parameters: FlannParameters = field(default_factory=FlannParameters)

    def __post_init__(self) -> None:
        if not self.descriptor_kind.is_matchable:
            raise ValueError(
                f"{self.descriptor_kind.value} descriptors cannot be matched; the "
                "detector produces keypoints only"
            )
        if self.neighbor_count < 1:
            raise ValueError(f"neighbor_count must be at least 1, got {self.neighbor_count}")
        if self.is_ratio_test_enabled and self.neighbor_count < MINIMUM_RATIO_TEST_NEIGHBORS:
            raise ValueError(
                "the ratio test compares the two nearest neighbours, so it needs "
                f"neighbor_count >= {MINIMUM_RATIO_TEST_NEIGHBORS}, got "
                f"{self.neighbor_count}"
            )
        if not 0.0 < self.ratio_threshold < 1.0:
            raise ValueError(
                f"ratio_threshold must lie strictly between 0 and 1, got {self.ratio_threshold}"
            )
        if self.max_distance is not None and self.max_distance <= 0.0:
            raise ValueError(f"max_distance must be positive when set, got {self.max_distance}")
        if self.block_size < 1:
            raise ValueError(f"block_size must be at least 1, got {self.block_size}")

    @property
    def required_neighbor_count(self) -> int:
        """
        Number of neighbours the matching pipeline actually reads.

        The ratio test compares the two nearest neighbours, so it needs the configured
        retrieval depth. Without it only the nearest neighbour is ever read, and
        retrieving more would be work thrown away — measurably so for the backends that
        build a match object per neighbour.

        Returns
        -------
        int
            ``neighbor_count`` when the ratio test is enabled, otherwise one.
        """
        if self.is_ratio_test_enabled:
            return self.neighbor_count
        return SINGLE_NEIGHBOR

    @property
    def distance_metric(self) -> DistanceMetric:
        """
        Metric implied by the descriptor kind.

        Returns
        -------
        DistanceMetric
            Hamming for binary descriptors, Euclidean for float descriptors.
        """
        return self.descriptor_kind.distance_metric

    def build_search(self) -> KnnSearch:
        """
        Build the nearest-neighbour search these parameters configure.

        Returns
        -------
        KnnSearch
            Search object for the selected backend.
        """
        match self.backend:
            case MatchBackend.BRUTE_FORCE:
                return BruteForceKnnSearch(metric=self.distance_metric)
            case MatchBackend.NUMPY:
                return NumpyKnnSearch(
                    metric=self.distance_metric,
                    block_size=self.block_size,
                )
            case MatchBackend.FLANN:
                return FlannKnnSearch(
                    metric=self.distance_metric,
                    trees=self.flann_parameters.trees,
                    checks=self.flann_parameters.checks,
                    table_count=self.flann_parameters.table_count,
                    key_size=self.flann_parameters.key_size,
                    multi_probe_level=self.flann_parameters.multi_probe_level,
                )
