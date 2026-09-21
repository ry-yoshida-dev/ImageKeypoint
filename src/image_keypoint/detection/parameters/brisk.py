from __future__ import annotations

from dataclasses import dataclass

from ..method import DetectionMethod
from .feature2d import BackendArguments, Feature2DParameters


@dataclass(frozen=True)
class BriskParameters(Feature2DParameters):
    """
    Configuration of the BRISK detector and descriptor.

    Attributes
    ----------
    threshold : int
        AGAST detection threshold. Lower values detect more keypoints.
    octave_count : int
        Number of detection octaves. ``0`` runs a single scale, which gives up scale
        invariance for speed.
    pattern_scale : float
        Scale applied to the sampling pattern around each keypoint.
    """

    method: DetectionMethod = DetectionMethod.BRISK
    threshold: int = 30
    octave_count: int = 3
    pattern_scale: float = 1.0

    def __post_init__(self) -> None:
        self._require_method(DetectionMethod.BRISK)
        super().__post_init__()
        if self.threshold < 0:
            raise ValueError(f"threshold must not be negative, got {self.threshold}")
        if self.octave_count < 0:
            raise ValueError(f"octave_count must not be negative, got {self.octave_count}")
        if self.pattern_scale <= 0.0:
            raise ValueError(f"pattern_scale must be positive, got {self.pattern_scale}")

    def backend_arguments(self) -> BackendArguments:
        """
        Keyword arguments for ``cv2.BRISK_create``.

        Returns
        -------
        BackendArguments
            Arguments named as the OpenCV factory declares them.
        """
        return {
            "thresh": self.threshold,
            "octaves": self.octave_count,
            "patternScale": self.pattern_scale,
        }
