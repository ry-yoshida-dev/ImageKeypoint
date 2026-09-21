from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from ..method import DetectionMethod
from .corner_response import CornerResponseParameters

if TYPE_CHECKING:
    from ..detectors import ShiTomasiDetector


@dataclass(frozen=True)
class ShiTomasiParameters(CornerResponseParameters):
    """
    Configuration of the Shi-Tomasi corner detector.

    The score is the smaller eigenvalue of the local autocorrelation matrix, which is
    the quantity ``cv2.goodFeaturesToTrack`` ranks by but never reports. Taking the
    response map directly keeps that score, so the corners arrive with a usable
    ``responses`` column.

    ``response_threshold`` plays the part of OpenCV's ``qualityLevel`` and
    ``non_max_window_size`` that of its ``minDistance``; cap the corner count with
    ``max_keypoints``.
    """

    method: DetectionMethod = DetectionMethod.SHI_TOMASI

    def __post_init__(self) -> None:
        self._require_method(DetectionMethod.SHI_TOMASI)
        super().__post_init__()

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
