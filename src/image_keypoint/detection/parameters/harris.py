from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from ..method import DetectionMethod
from .corner_response import CornerResponseParameters

if TYPE_CHECKING:
    from ..detectors import HarrisDetector


@dataclass(frozen=True)
class HarrisParameters(CornerResponseParameters):
    """
    Configuration of the Harris corner detector.

    Attributes
    ----------
    free_parameter : float
        The ``k`` of ``R = det(M) - k * trace(M) ** 2``. Smaller values detect more
        corners.
    """

    method: DetectionMethod = DetectionMethod.HARRIS
    free_parameter: float = 0.04

    def __post_init__(self) -> None:
        self._require_method(DetectionMethod.HARRIS)
        super().__post_init__()
        if self.free_parameter <= 0.0:
            raise ValueError(f"free_parameter must be positive, got {self.free_parameter}")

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
