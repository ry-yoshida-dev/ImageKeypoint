from __future__ import annotations

from dataclasses import dataclass, field
from typing import override

from dataclass_initializer import DataclassInitializer

from ...descriptor import DistanceMetric
from .method import SearchMethod
from .parameter import SearchParameters
from .protocol import KnnSearcher


@dataclass(frozen=True, eq=False)
class SearchMethodConfig:
    """
    A nearest-descriptor search method and its parameters, as written in a config section.

    Builds from a section such as ``{method: flann, parameters: {checks: 100}}`` through
    DataclassInitializer or DictConfigHandler. The parameters are validated on
    construction, and two configs are equal when they build equal parameters.

    Attributes
    ----------
    method : SearchMethod
        The method, written by value.
    parameters : dict[str, object | None]
        Fields of the method's parameter class; missing fields take their defaults.
    """

    method: SearchMethod = SearchMethod.BRUTE_FORCE
    parameters: dict[str, object | None] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _ = self.build_parameters()

    @override
    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SearchMethodConfig):
            return NotImplemented
        return self.build_parameters() == other.build_parameters()

    @override
    def __hash__(self) -> int:
        return hash(self.build_parameters())

    def build_parameters(self) -> SearchParameters:
        """
        Build the parameters of the method.

        Returns
        -------
        SearchParameters
            The parameters.
        """
        return DataclassInitializer.build(SearchParameters.type_of(self.method), self.parameters)

    def build_searcher(self, metric: DistanceMetric) -> KnnSearcher:
        """
        Build the searcher of the method.

        Parameters
        ----------
        metric : DistanceMetric
            Distance function used to compare descriptors.

        Returns
        -------
        KnnSearcher
            The searcher.
        """
        return self.build_parameters().build_searcher(metric)
