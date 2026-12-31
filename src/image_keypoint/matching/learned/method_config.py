from __future__ import annotations

from dataclasses import dataclass, field
from typing import override

from dataclass_initializer import DataclassInitializer

from ..protocol import DetectionMatcher
from .method import LearnedMatchingMethod
from .parameter import LearnedMatchingParameters


@dataclass(frozen=True, eq=False)
class LearnedMatchingMethodConfig:
    """
    A learned matching method and its parameters, as written in a config section.

    Builds from a section such as ``{method: loma, parameters: {model: loma_b128}}`` through
    DataclassInitializer or DictConfigHandler. The parameters are validated on construction,
    and two configs are equal when they build equal parameters.

    Attributes
    ----------
    method : LearnedMatchingMethod
        The method, written by value.
    parameters : dict[str, object | None]
        Fields of the method's parameter class; missing fields take their defaults.
    """

    method: LearnedMatchingMethod
    parameters: dict[str, object | None] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _ = self.build_parameters()

    @override
    def __eq__(self, other: object) -> bool:
        if not isinstance(other, LearnedMatchingMethodConfig):
            return NotImplemented
        return self.build_parameters() == other.build_parameters()

    @override
    def __hash__(self) -> int:
        return hash(self.build_parameters())

    def build_parameters(self) -> LearnedMatchingParameters:
        """
        Build the parameters of the method.

        Returns
        -------
        LearnedMatchingParameters
            The parameters.
        """
        return DataclassInitializer.build(
            LearnedMatchingParameters.type_of(self.method), self.parameters
        )

    def build_matcher(self) -> DetectionMatcher:
        """
        Build the matcher of the method.

        Returns
        -------
        DetectionMatcher
            The matcher.
        """
        return self.build_parameters().build_matcher()
