from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, override

from parameter_validator import ParameterValidator

from .....descriptor import DistanceMetric
from ...method import SearchMethod
from ...parameter import SearchParameters

if TYPE_CHECKING:
    from .searcher import NumpyKnnSearcher

DEFAULT_BLOCK_SIZE = 2048


@dataclass(frozen=True)
class NumpySearchParameters(SearchParameters, method=SearchMethod.NUMPY):
    """
    Settings of the exact block-wise NumPy search.

    Attributes
    ----------
    block_size : int
        Number of query descriptors handled per slice, which bounds peak memory.
    """

    block_size: int = DEFAULT_BLOCK_SIZE

    def __post_init__(self) -> None:
        ParameterValidator.require_integers(block_size=self.block_size)
        if self.block_size < 1:
            raise ValueError(f"block_size must be at least 1, got {self.block_size}")

    @override
    def build_searcher(self, metric: DistanceMetric) -> NumpyKnnSearcher:
        """
        Build the NumPy searcher these parameters configure.

        Parameters
        ----------
        metric : DistanceMetric
            Distance function used to compare descriptors.

        Returns
        -------
        NumpyKnnSearcher
            The searcher.
        """
        from .searcher import NumpyKnnSearcher

        return NumpyKnnSearcher(metric=metric, parameters=self)
