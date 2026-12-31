from __future__ import annotations

from dataclasses import dataclass

from parameter_validator import ParameterValidator

from ....method import DetectionMethod
from ....protocol import KeypointDetector
from ..parameter import LearnedDetectionParameters
from .descriptor import DedodeModel
from .model import DadModel


@dataclass(frozen=True)
class DadParameters(LearnedDetectionParameters, method=DetectionMethod.DAD):
    """
    Configuration of the DaD detector.

    DaD finds keypoints and describes none. Choose a ``descriptor`` to make them matchable;
    it is a second, larger network.

    Attributes
    ----------
    model : DadModel
        Published weights to run.
    suppression_radius : int
        Radius in pixels of the network input within which a keypoint suppresses weaker ones,
        and of the window its position is refined in. At least one.
    descriptor : DedodeModel | None
        DeDoDe descriptor computed at the keypoints, or ``None`` for keypoints only. A LoMa
        matcher needs the one named by ``LomaModel.descriptor_model``.
    descriptor_input_size : int
        Side in pixels of the square the image is resized to for the descriptor network,
        whatever its aspect ratio. A multiple of 56, which suits every descriptor.
    """

    model: DadModel = DadModel.DAD
    suppression_radius: int = 1
    descriptor: DedodeModel | None = None
    descriptor_input_size: int = 784

    def __post_init__(self) -> None:
        super().__post_init__()
        ParameterValidator.require_instances(DadModel, model=self.model)
        ParameterValidator.require_integers(
            suppression_radius=self.suppression_radius,
            descriptor_input_size=self.descriptor_input_size,
        )
        if self.descriptor is not None:
            ParameterValidator.require_instances(DedodeModel, descriptor=self.descriptor)
        if self.suppression_radius < 1:
            raise ValueError(
                f"suppression_radius must be at least 1, got {self.suppression_radius}"
            )
        if self.descriptor_input_size <= 0 or self.descriptor_input_size % 56 != 0:
            raise ValueError(
                "descriptor_input_size must be a positive multiple of 56, got "
                f"{self.descriptor_input_size}"
            )

    def build_detector(self) -> KeypointDetector:
        """
        Load the networks, downloading their weights on first use.

        Returns
        -------
        KeypointDetector
            Detector bound to this configuration.
        """
        from .detector import DadDetector

        return DadDetector(parameters=self)
