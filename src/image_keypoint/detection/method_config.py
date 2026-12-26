from __future__ import annotations

from dataclasses import dataclass, field
from typing import override

from dataclass_initializer import DataclassInitializer

from .method import DetectionMethod
from .parameter import DetectionParameters
from .protocol import KeypointDetection


@dataclass(frozen=True, eq=False)
class DetectionMethodConfig:
    """
    A detection method and its parameters, as written in a config section.

    Builds from a section such as ``{method: SIFT, parameters: {feature_count: 4000}}``
    through DataclassInitializer or DictConfigHandler. The parameters are validated on
    construction, and two configs are equal when they build equal parameters.

    Attributes
    ----------
    method : DetectionMethod
        The method, written by value.
    parameters : dict[str, object | None]
        Fields of the method's parameter class; missing fields take their defaults.
    """

    method: DetectionMethod
    parameters: dict[str, object | None] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _ = self.build_parameters()

    @override
    def __eq__(self, other: object) -> bool:
        if not isinstance(other, DetectionMethodConfig):
            return NotImplemented
        return self.build_parameters() == other.build_parameters()

    @override
    def __hash__(self) -> int:
        return hash(self.build_parameters())

    def build_parameters(self) -> DetectionParameters:
        """
        Build the parameters of the method.

        Returns
        -------
        DetectionParameters
            The parameters.
        """
        return DataclassInitializer.build(DetectionParameters.type_of(self.method), self.parameters)

    def build_detector(self) -> KeypointDetection:
        """
        Build the detector of the method.

        Returns
        -------
        KeypointDetection
            The detector.
        """
        return self.build_parameters().build_detector()
