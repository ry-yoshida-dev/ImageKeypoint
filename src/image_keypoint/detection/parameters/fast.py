from __future__ import annotations

from dataclasses import dataclass

from ..method import DetectionMethod
from .fast_type import FastType
from .feature2d import BackendArguments, Feature2DParameters


@dataclass(frozen=True)
class FastParameters(Feature2DParameters):
    """
    Configuration of the FAST corner detector.

    FAST produces no descriptors of its own. Set ``is_brief_applied`` to make its
    corners matchable.

    Attributes
    ----------
    threshold : int
        Intensity difference between the centre pixel and the ring that the segment
        test must exceed. Lower values detect more corners.
    is_non_max_suppressed : bool
        Whether to keep only corners that dominate their neighbourhood.
    detector_type : FastType
        Segment-test neighbourhood examined around each candidate pixel.
    """

    method: DetectionMethod = DetectionMethod.FAST
    threshold: int = 10
    is_non_max_suppressed: bool = True
    detector_type: FastType = FastType.TYPE_9_16

    def __post_init__(self) -> None:
        self._require_method(DetectionMethod.FAST)
        super().__post_init__()
        if self.threshold < 0:
            raise ValueError(f"threshold must not be negative, got {self.threshold}")

    def backend_arguments(self) -> BackendArguments:
        """
        Keyword arguments for ``cv2.FastFeatureDetector_create``.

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
