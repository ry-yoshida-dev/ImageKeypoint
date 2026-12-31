from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

from parameter_validator import ParameterValidator

from .....detection import DetectionMethod
from ....protocol import DetectionMatcher
from ...method import LearnedMatchingMethod
from ...parameter import LearnedMatchingParameters
from .model import LightGlueModel


@dataclass(frozen=True)
class LightGlueParameters(LearnedMatchingParameters, method=LearnedMatchingMethod.LIGHT_GLUE):
    """
    Configuration of the LightGlue matcher.

    Attributes
    ----------
    model : LightGlueModel
        Published weights to run, chosen by the detector.
    stopping_confidence : float | None
        Share of keypoints in ``(0, 1)`` that must be settled for the network to stop before
        its last layer, or ``None`` to run every layer. Lower values are faster.
    pruning_confidence : float | None
        Confidence in ``(0, 1)`` that a keypoint has no match at which it is left out of the
        later layers, or ``None`` to keep all of them. Lower values are faster.
    """

    DESCRIPTOR_DIMENSION: ClassVar[int] = 128
    model: LightGlueModel = LightGlueModel.ALIKED
    stopping_confidence: float | None = 0.95
    pruning_confidence: float | None = 0.99

    def __post_init__(self) -> None:
        super().__post_init__()
        ParameterValidator.require_instances(LightGlueModel, model=self.model)
        if self.stopping_confidence is not None:
            ParameterValidator.require_open_unit_interval(
                stopping_confidence=self.stopping_confidence
            )
        if self.pruning_confidence is not None:
            ParameterValidator.require_open_unit_interval(
                pruning_confidence=self.pruning_confidence
            )

    @property
    def detection_method(self) -> DetectionMethod:
        """
        Detector whose keypoints the chosen weights were trained on.

        Returns
        -------
        DetectionMethod
            The method named by ``model``.
        """
        return self.model.detection_method

    @property
    def descriptor_dimension(self) -> int:
        """
        Length of the descriptors the chosen weights were trained on.

        Returns
        -------
        int
            128 for all of them.
        """
        return self.DESCRIPTOR_DIMENSION

    def build_matcher(self) -> DetectionMatcher:
        """
        Load the network, downloading its weights on first use.

        Returns
        -------
        DetectionMatcher
            Matcher bound to this configuration.
        """
        from .matcher import LightGlueMatcher

        return LightGlueMatcher(parameters=self)
