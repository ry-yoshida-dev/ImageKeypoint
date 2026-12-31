from __future__ import annotations

from dataclasses import dataclass

from parameter_validator import ParameterValidator

from ....method import DetectionMethod
from ....protocol import KeypointDetector
from ..parameter import LearnedDetectionParameters
from .model import AlikedModel


@dataclass(frozen=True)
class AlikedParameters(LearnedDetectionParameters, method=DetectionMethod.ALIKED):
    """
    Configuration of the ALIKED detector.

    Attributes
    ----------
    model : AlikedModel
        Published network to run.
    suppression_radius : int
        Radius in pixels of the network input within which a keypoint suppresses weaker ones,
        and of the window its position is refined in. At least one.
    detection_threshold : float
        Score in ``[0, 1)`` a keypoint must exceed. Lower values find more keypoints in
        images with little texture.
    """

    model: AlikedModel = AlikedModel.N16
    suppression_radius: int = 2
    detection_threshold: float = 0.2

    def __post_init__(self) -> None:
        super().__post_init__()
        ParameterValidator.require_instances(AlikedModel, model=self.model)
        ParameterValidator.require_integers(suppression_radius=self.suppression_radius)
        ParameterValidator.require_finite_numbers(detection_threshold=self.detection_threshold)
        if self.suppression_radius < 1:
            raise ValueError(
                f"suppression_radius must be at least 1, got {self.suppression_radius}"
            )
        if not 0.0 <= self.detection_threshold < 1.0:
            raise ValueError(
                f"detection_threshold must lie in [0, 1), got {self.detection_threshold}"
            )

    def build_detector(self) -> KeypointDetector:
        """
        Load the network, downloading its weights on first use.

        Returns
        -------
        KeypointDetector
            Detector bound to this configuration.
        """
        from .detector import AlikedDetector

        return AlikedDetector(parameters=self)
