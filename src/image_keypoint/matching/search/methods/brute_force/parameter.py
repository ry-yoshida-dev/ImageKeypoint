from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, override

from .....descriptor import DistanceMetric
from ...method import SearchMethod
from ...parameter import SearchParameters

if TYPE_CHECKING:
    from .searcher import BruteForceKnnSearcher


@dataclass(frozen=True)
class BruteForceSearchParameters(SearchParameters, method=SearchMethod.BRUTE_FORCE):
    """
    Settings of the exact search through ``cv2.BFMatcher``, which has none to set.

    The class exists so that every search method is configured the same way.
    """

    @override
    def build_searcher(self, metric: DistanceMetric) -> BruteForceKnnSearcher:
        """
        Build the brute-force searcher.

        Parameters
        ----------
        metric : DistanceMetric
            Distance function used to compare descriptors.

        Returns
        -------
        BruteForceKnnSearcher
            The searcher.
        """
        from .searcher import BruteForceKnnSearcher

        return BruteForceKnnSearcher(metric=metric)
