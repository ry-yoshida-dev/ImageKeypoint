from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, override

from parameter_validator import ParameterValidator

from .....descriptor import DistanceMetric
from ...method import SearchMethod
from ...parameter import SearchParameters

if TYPE_CHECKING:
    from .searcher import FlannKnnSearcher


@dataclass(frozen=True)
class FlannSearchParameters(SearchParameters, method=SearchMethod.FLANN):
    """
    Index and search settings of the approximate FLANN search.

    Only the fields relevant to the chosen index type are used: ``trees`` for the
    randomised k-d trees built over real-valued descriptors, and ``table_count``,
    ``key_size`` and ``multi_probe_level`` for the hash tables built over binary ones.
    The index type itself follows from the metric and is not configurable.

    Attributes
    ----------
    trees : int
        Number of randomised k-d trees.
    checks : int
        Number of leaves visited per query. Higher values trade speed for recall.
    table_count : int
        Number of hash tables.
    key_size : int
        Hash key length in bits.
    multi_probe_level : int
        Number of neighbouring hash buckets probed per query.
    """

    trees: int = 5
    checks: int = 50
    table_count: int = 6
    key_size: int = 12
    multi_probe_level: int = 1

    def __post_init__(self) -> None:
        ParameterValidator.require_integers(
            trees=self.trees,
            checks=self.checks,
            table_count=self.table_count,
            key_size=self.key_size,
            multi_probe_level=self.multi_probe_level,
        )
        if self.trees < 1:
            raise ValueError(f"trees must be at least 1, got {self.trees}")
        if self.checks < 1:
            raise ValueError(f"checks must be at least 1, got {self.checks}")
        if self.table_count < 1:
            raise ValueError(f"table_count must be at least 1, got {self.table_count}")
        if self.key_size < 1:
            raise ValueError(f"key_size must be at least 1, got {self.key_size}")
        if self.multi_probe_level < 0:
            raise ValueError(
                f"multi_probe_level must not be negative, got {self.multi_probe_level}"
            )

    @override
    def build_searcher(self, metric: DistanceMetric) -> FlannKnnSearcher:
        """
        Build the FLANN searcher these parameters configure.

        Parameters
        ----------
        metric : DistanceMetric
            Distance function used to compare descriptors, which selects the index type.

        Returns
        -------
        FlannKnnSearcher
            The searcher.
        """
        from .searcher import FlannKnnSearcher

        return FlannKnnSearcher(metric=metric, parameters=self)
