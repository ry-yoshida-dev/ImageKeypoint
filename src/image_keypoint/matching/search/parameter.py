from __future__ import annotations

from abc import ABC, abstractmethod
from typing import ClassVar

from ...descriptor import DistanceMetric
from .method import SearchMethod
from .protocol import KnnSearcher


class SearchParameters(ABC):
    """
    Base class for the parameters of a nearest-descriptor search method.

    Each concrete subclass names its method in the class statement, such as
    ``class FlannSearchParameters(SearchParameters, method=SearchMethod.FLANN)``, which
    registers it so that :meth:`type_of` finds the parameter class of a method.

    Attributes
    ----------
    method : SearchMethod
        The method these parameters configure.
    """

    method: ClassVar[SearchMethod]
    _types: ClassVar[dict[SearchMethod, type[SearchParameters]]] = {}

    def __init_subclass__(cls, *, method: SearchMethod) -> None:
        super().__init_subclass__()
        if method in SearchParameters._types:
            raise TypeError(f"{method.value} already has parameters")
        cls.method = method
        SearchParameters._types[method] = cls

    @staticmethod
    def type_of(method: SearchMethod) -> type[SearchParameters]:
        """
        Get the parameter class of a method.

        Parameters
        ----------
        method : SearchMethod
            The method.

        Returns
        -------
        type[SearchParameters]
            The registered parameter class.
        """
        return SearchParameters._types[method]

    @abstractmethod
    def build_searcher(self, metric: DistanceMetric) -> KnnSearcher:
        """
        Build the searcher these parameters configure.

        Parameters
        ----------
        metric : DistanceMetric
            Distance function used to compare descriptors.

        Returns
        -------
        KnnSearcher
            The searcher.
        """
