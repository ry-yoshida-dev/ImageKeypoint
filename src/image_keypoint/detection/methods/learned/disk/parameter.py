from __future__ import annotations

from dataclasses import dataclass

from parameter_validator import ParameterValidator

from ....method import DetectionMethod
from ....protocol import KeypointDetector
from ..parameter import LearnedDetectionParameters
from .model import DiskModel


@dataclass(frozen=True)
class DiskParameters(LearnedDetectionParameters, method=DetectionMethod.DISK):
    """
    Configuration of the DISK detector.

    Attributes
    ----------
    model : DiskModel
        Published weights to run.
    suppression_radius : int
        Radius in pixels of the network input within which a keypoint suppresses weaker ones.
    detection_threshold : float
        Score a keypoint must exceed. Scores are unbounded logits.
    """

    model: DiskModel = DiskModel.DEPTH
    suppression_radius: int = 2
    detection_threshold: float = 0.0

    def __post_init__(self) -> None:
        super().__post_init__()
        ParameterValidator.require_instances(DiskModel, model=self.model)
        ParameterValidator.require_integers(suppression_radius=self.suppression_radius)
        ParameterValidator.require_finite_numbers(detection_threshold=self.detection_threshold)
        if self.suppression_radius < 0:
            raise ValueError(
                f"suppression_radius must not be negative, got {self.suppression_radius}"
            )

    def build_detector(self) -> KeypointDetector:
        """
        Load the network, downloading its weights on first use.

        Returns
        -------
        KeypointDetector
            Detector bound to this configuration.
        """
        from .detector import DiskDetector

        return DiskDetector(parameters=self)
