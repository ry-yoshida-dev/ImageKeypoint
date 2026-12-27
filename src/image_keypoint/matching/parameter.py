from __future__ import annotations

from dataclasses import dataclass, field

from parameter_validator import ParameterValidator

from ..descriptor import DescriptorKind, DistanceMetric
from .cross_check_method import CrossCheckMethod
from .knn_match_array import MINIMUM_RATIO_TEST_NEIGHBORS, SINGLE_NEIGHBOR
from .search import KnnSearcher, SearchMethodConfig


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
    search : SearchMethodConfig
        Nearest-neighbour search method and its parameters.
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
    """

    descriptor_kind: DescriptorKind
    search: SearchMethodConfig = field(default_factory=lambda: SearchMethodConfig())
    neighbor_count: int = 2
    is_ratio_test_enabled: bool = True
    ratio_threshold: float = 0.75
    is_cross_check_enabled: bool = False
    cross_check_method: CrossCheckMethod = CrossCheckMethod.MUTUAL_NEAREST
    max_distance: float | None = None

    def __post_init__(self) -> None:
        ParameterValidator.require_instances(DescriptorKind, descriptor_kind=self.descriptor_kind)
        ParameterValidator.require_instances(SearchMethodConfig, search=self.search)
        ParameterValidator.require_integers(neighbor_count=self.neighbor_count)
        ParameterValidator.require_booleans(
            is_ratio_test_enabled=self.is_ratio_test_enabled,
            is_cross_check_enabled=self.is_cross_check_enabled,
        )
        ParameterValidator.require_open_unit_interval(ratio_threshold=self.ratio_threshold)
        ParameterValidator.require_instances(
            CrossCheckMethod, cross_check_method=self.cross_check_method
        )
        if self.max_distance is not None:
            ParameterValidator.require_real_numbers(max_distance=self.max_distance)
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
        if self.max_distance is not None and self.max_distance <= 0.0:
            raise ValueError(f"max_distance must be positive when set, got {self.max_distance}")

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

    def build_searcher(self) -> KnnSearcher:
        """
        Build the nearest-neighbour searcher these parameters configure.

        Returns
        -------
        KnnSearcher
            Search object for the selected backend.
        """
        return self.search.build_searcher(self.distance_metric)
