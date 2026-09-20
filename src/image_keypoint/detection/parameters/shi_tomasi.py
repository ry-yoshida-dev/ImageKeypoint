from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from ..method import DetectionMethod
from .detection import DetectionParameters

if TYPE_CHECKING:
    from ..detectors import ShiTomasiDetector


@dataclass
class ShiTomasiParameters(DetectionParameters):
    """
    Configuration of the Shi-Tomasi corner detector backed by
    ``cv2.goodFeaturesToTrack``.

    Attributes
    ----------
    max_corners : int
        Upper bound on the number of corners returned. OpenCV keeps the strongest.
    quality_level : float
        Fraction of the best corner score a candidate must reach, in ``(0, 1)``. Higher
        values keep fewer but better corners.
    min_distance : float
        Smallest allowed distance in pixels between two returned corners. Higher values
        spread the corners out.
    block_size : int
        Side length of the window the local autocorrelation matrix is summed over.
    is_harris_used : bool
        Whether to score corners with the Harris response instead of the minimum
        eigenvalue.
    free_parameter : float
        The ``k`` of the Harris response. Ignored when ``is_harris_used`` is ``False``.
    """

    method: DetectionMethod = DetectionMethod.SHI_TOMASI
    max_corners: int = 1000
    quality_level: float = 0.01
    min_distance: float = 1.0
    block_size: int = 3
    is_harris_used: bool = False
    free_parameter: float = 0.04

    def __post_init__(self) -> None:
        if self.method is not DetectionMethod.SHI_TOMASI:
            raise ValueError(
                f"ShiTomasiParameters configures {DetectionMethod.SHI_TOMASI.value}, "
                f"got method={self.method.value}"
            )
        super().__post_init__()
        if self.max_corners <= 0:
            raise ValueError(f"max_corners must be positive, got {self.max_corners}")
        if not 0.0 < self.quality_level < 1.0:
            raise ValueError(
                f"quality_level must lie strictly between 0 and 1, got {self.quality_level}"
            )
        if self.min_distance <= 0.0:
            raise ValueError(f"min_distance must be positive, got {self.min_distance}")
        if self.block_size <= 0:
            raise ValueError(f"block_size must be positive, got {self.block_size}")
        if self.free_parameter <= 0.0:
            raise ValueError(f"free_parameter must be positive, got {self.free_parameter}")

    def build_detector(self) -> ShiTomasiDetector:
        """
        Build the Shi-Tomasi detector these parameters configure.

        Returns
        -------
        ShiTomasiDetector
            Detector bound to this configuration.
        """
        from ..detectors import ShiTomasiDetector

        return ShiTomasiDetector(parameters=self)
