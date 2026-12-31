from __future__ import annotations

from dataclasses import dataclass

from parameter_validator import ParameterValidator

from .....detection import DetectionMethod
from ....protocol import DetectionMatcher
from ...method import LearnedMatchingMethod
from ...parameter import LearnedMatchingParameters
from .model import LomaModel


@dataclass(frozen=True)
class LomaParameters(LearnedMatchingParameters, method=LearnedMatchingMethod.LOMA):
    """
    Configuration of the LoMa matcher.

    It matches DaD keypoints detected with ``model.descriptor_model``. Descriptors of another
    model with the same length cannot be told apart from their values, and match badly.

    Attributes
    ----------
    model : LomaModel
        Published matcher to run.
    """

    model: LomaModel = LomaModel.LOMA_B128

    def __post_init__(self) -> None:
        super().__post_init__()
        ParameterValidator.require_instances(LomaModel, model=self.model)

    @property
    def detection_method(self) -> DetectionMethod:
        """
        Detector whose keypoints the chosen weights were trained on.

        Returns
        -------
        DetectionMethod
            Always ``DAD``.
        """
        return DetectionMethod.DAD

    @property
    def descriptor_dimension(self) -> int:
        """
        Length of the descriptors the chosen weights were trained on.

        Returns
        -------
        int
            Length of the descriptors of ``model.descriptor_model``.
        """
        return self.model.descriptor_model.dimension

    def build_matcher(self) -> DetectionMatcher:
        """
        Load the network, downloading its weights on first use.

        Returns
        -------
        DetectionMatcher
            Matcher bound to this configuration.
        """
        from .matcher import LomaMatcher

        return LomaMatcher(parameters=self)
