from __future__ import annotations

from dataclasses import dataclass

from parameter_validator import ParameterValidator

from ....feature2d import BackendArguments, Feature2DParameters
from ....method import DetectionMethod
from .detector_type import AgastType


@dataclass(frozen=True)
class AgastParameters(Feature2DParameters, method=DetectionMethod.AGAST):
    """
    Configuration of the AGAST corner detector.

    AGAST produces no descriptors of its own. Set ``is_brief_applied`` to make its
    corners matchable.

    Attributes
    ----------
    threshold : int
        Intensity difference between the centre pixel and the ring that the segment
        test must exceed. Lower values detect more corners.
    is_non_max_suppressed : bool
        Whether to keep only corners that dominate their neighbourhood.
    detector_type : AgastType
        Decision tree used for the segment test.
    """

    threshold: int = 10
    is_non_max_suppressed: bool = True
    detector_type: AgastType = AgastType.OAST_9_16

    def __post_init__(self) -> None:
        super().__post_init__()
        ParameterValidator.require_integers(threshold=self.threshold)
        ParameterValidator.require_booleans(is_non_max_suppressed=self.is_non_max_suppressed)
        ParameterValidator.require_instances(AgastType, detector_type=self.detector_type)
        if self.threshold < 0:
            raise ValueError(f"threshold must not be negative, got {self.threshold}")

    def backend_arguments(self) -> BackendArguments:
        """
        Keyword arguments for ``cv2.AgastFeatureDetector_create``.

        Returns
        -------
        BackendArguments
            Arguments named as the OpenCV factory declares them.
        """
        return {
            "threshold": self.threshold,
            "nonmaxSuppression": self.is_non_max_suppressed,
            "type": self.detector_type.cv2_flag,
        }
