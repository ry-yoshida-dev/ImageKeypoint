from __future__ import annotations

from dataclasses import dataclass

from ..method import DetectionMethod
from .agast_type import AgastType
from .feature2d import BackendArguments, Feature2DParameters


@dataclass(frozen=True)
class AgastParameters(Feature2DParameters):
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

    method: DetectionMethod = DetectionMethod.AGAST
    threshold: int = 10
    is_non_max_suppressed: bool = True
    detector_type: AgastType = AgastType.OAST_9_16

    def __post_init__(self) -> None:
        self._require_method(DetectionMethod.AGAST)
        super().__post_init__()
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
