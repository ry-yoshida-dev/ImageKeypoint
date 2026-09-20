from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from ..method import DetectionMethod
from .detection import DetectionParameters

if TYPE_CHECKING:
    from ..detectors import HarrisDetector


@dataclass
class HarrisParameters(DetectionParameters):
    """
    Configuration of the Harris corner detector.

    Attributes
    ----------
    block_size : int
        Side length of the window the local autocorrelation matrix is summed over.
    aperture_size : int
        Sobel aperture used for the image derivatives. A small odd number; larger values
        are more tolerant of noise.
    free_parameter : float
        The ``k`` of ``R = det(M) - k * trace(M) ** 2``. Smaller values detect more
        corners.
    response_threshold : float
        Fraction of the strongest response a pixel must reach to be kept, in ``(0, 1)``.
    is_non_max_suppressed : bool
        Whether to keep only local response maxima. Without it a single corner yields a
        cluster of adjacent pixels.
    non_max_window_size : int
        Side length of the neighbourhood a kept pixel must dominate. Ignored when
        ``is_non_max_suppressed`` is ``False``.
    """

    method: DetectionMethod = DetectionMethod.HARRIS
    block_size: int = 2
    aperture_size: int = 3
    free_parameter: float = 0.04
    response_threshold: float = 0.01
    is_non_max_suppressed: bool = True
    non_max_window_size: int = 3

    def __post_init__(self) -> None:
        if self.method is not DetectionMethod.HARRIS:
            raise ValueError(
                f"HarrisParameters configures {DetectionMethod.HARRIS.value}, "
                f"got method={self.method.value}"
            )
        super().__post_init__()
        if self.block_size <= 0:
            raise ValueError(f"block_size must be positive, got {self.block_size}")
        if self.aperture_size <= 0 or self.aperture_size % 2 == 0:
            raise ValueError(
                f"aperture_size must be a positive odd number, got {self.aperture_size}"
            )
        if self.free_parameter <= 0.0:
            raise ValueError(f"free_parameter must be positive, got {self.free_parameter}")
        if not 0.0 < self.response_threshold < 1.0:
            raise ValueError(
                "response_threshold must lie strictly between 0 and 1, got "
                f"{self.response_threshold}"
            )
        if self.non_max_window_size <= 0 or self.non_max_window_size % 2 == 0:
            raise ValueError(
                f"non_max_window_size must be a positive odd number, got {self.non_max_window_size}"
            )

    def build_detector(self) -> HarrisDetector:
        """
        Build the Harris detector these parameters configure.

        Returns
        -------
        HarrisDetector
            Detector bound to this configuration.
        """
        from ..detectors import HarrisDetector

        return HarrisDetector(parameters=self)
