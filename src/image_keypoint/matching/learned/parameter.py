from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import ClassVar

from inference_engine import Device, Precision
from parameter_validator import ParameterValidator

from ...detection import DetectionMethod
from ..protocol import DetectionMatcher
from .method import LearnedMatchingMethod


@dataclass(frozen=True)
class LearnedMatchingParameters(ABC):
    """
    Settings every learned matcher shares.

    Each concrete subclass names its method in the class statement, such as
    ``class LomaParameters(LearnedMatchingParameters, method=LearnedMatchingMethod.LOMA)``,
    which registers it so that :meth:`type_of` finds the parameter class of a method.

    Building a matcher downloads its weights on first use and loads the network, so build it
    once and call it for every pair.

    Attributes
    ----------
    method : LearnedMatchingMethod
        The method these parameters configure. A class attribute, not a field.
    confidence_threshold : float
        Confidence in ``[0, 1)`` a match must exceed.
    device : Device
        Device the network runs on. ``AUTO`` takes CUDA, then MPS, then the CPU.
    precision : Precision
        Floating-point type of the network.
    weights_path : str | None
        Local file of the same layout as the published weights, read instead of them, or
        ``None``.
    """

    method: ClassVar[LearnedMatchingMethod]
    _types: ClassVar[dict[LearnedMatchingMethod, type[LearnedMatchingParameters]]] = {}

    confidence_threshold: float = 0.1
    device: Device = Device.AUTO
    precision: Precision = Precision.FLOAT32
    weights_path: str | None = None

    def __init_subclass__(cls, *, method: LearnedMatchingMethod) -> None:
        super().__init_subclass__()
        if method in LearnedMatchingParameters._types:
            raise TypeError(f"{method.value} already has parameters")
        cls.method = method
        LearnedMatchingParameters._types[method] = cls

    def __post_init__(self) -> None:
        ParameterValidator.require_finite_numbers(confidence_threshold=self.confidence_threshold)
        ParameterValidator.require_instances(Device, device=self.device)
        ParameterValidator.require_instances(Precision, precision=self.precision)
        if not 0.0 <= self.confidence_threshold < 1.0:
            raise ValueError(
                f"confidence_threshold must lie in [0, 1), got {self.confidence_threshold}"
            )
        if self.weights_path is not None and not self.weights_path.strip():
            raise ValueError("weights_path must not be blank; use None for the published weights")

    @staticmethod
    def type_of(method: LearnedMatchingMethod) -> type[LearnedMatchingParameters]:
        """
        Get the parameter class of a method.

        Parameters
        ----------
        method : LearnedMatchingMethod
            The method.

        Returns
        -------
        type[LearnedMatchingParameters]
            The registered parameter class.
        """
        return LearnedMatchingParameters._types[method]

    @property
    @abstractmethod
    def detection_method(self) -> DetectionMethod:
        """
        Detector whose keypoints the chosen weights were trained on.

        Returns
        -------
        DetectionMethod
            The only method whose detections the matcher accepts.
        """

    @property
    @abstractmethod
    def descriptor_dimension(self) -> int:
        """
        Length of the descriptors the chosen weights were trained on.

        Returns
        -------
        int
            Column count the descriptors must have.
        """

    @abstractmethod
    def build_matcher(self) -> DetectionMatcher:
        """
        Load the network, downloading its weights on first use.

        Returns
        -------
        DetectionMatcher
            Matcher bound to this configuration.
        """
