from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from parameter_validator import ParameterValidator

from ....method import DetectionMethod
from ..parameter import CornerResponseParameters

if TYPE_CHECKING:
    from .detector import HarrisDetector


@dataclass(frozen=True)
class HarrisParameters(CornerResponseParameters, method=DetectionMethod.HARRIS):
    """
    Configuration of the Harris corner detector.

    Attributes
    ----------
    free_parameter : float
        The ``k`` of ``R = det(M) - k * trace(M) ** 2``. Smaller values detect more
        corners.
    """

    free_parameter: float = 0.04

    def __post_init__(self) -> None:
        super().__post_init__()
        ParameterValidator.require_finite_numbers(free_parameter=self.free_parameter)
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
        from .detector import HarrisDetector

        return HarrisDetector(parameters=self)
