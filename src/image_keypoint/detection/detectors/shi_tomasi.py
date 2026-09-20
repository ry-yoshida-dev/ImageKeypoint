from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from ...image_processing import GrayscaleConverter
from ...keypoint_array import KeypointArray
from ...type_alias import ImageArray, UInt8Array
from ..detector import Detector
from ..parameters import ShiTomasiParameters
from ..result import DetectionResult


@dataclass(repr=False, eq=False)
class ShiTomasiDetector(Detector[ShiTomasiParameters]):
    """
    Shi-Tomasi corner detector built on ``cv2.goodFeaturesToTrack``.

    OpenCV returns the corners already ordered from strongest to weakest but reports no
    score, so ``responses`` is left as ``nan``. Use ``max_corners`` to cap the count
    rather than ``max_keypoints``, which has no score to rank by here.

    Attributes
    ----------
    parameters : ShiTomasiParameters
        Configuration of this detector.
    """

    parameters: ShiTomasiParameters

    def _detect_prepared(
        self,
        image: ImageArray,
        mask: UInt8Array | None,
    ) -> DetectionResult:
        """
        Run ``cv2.goodFeaturesToTrack`` on a prepared image.

        Parameters
        ----------
        image : ImageArray
            Working image at detection resolution. Colour input is reduced to grayscale.
        mask : UInt8Array | None
            Working mask handed to OpenCV, which honours it during detection.

        Returns
        -------
        DetectionResult
            Corner keypoints in working-image coordinates, strongest first. Descriptors
            are always ``None``.
        """
        corners = cv2.goodFeaturesToTrack(
            image=GrayscaleConverter.to_grayscale(image),
            maxCorners=self.parameters.max_corners,
            qualityLevel=self.parameters.quality_level,
            minDistance=self.parameters.min_distance,
            mask=mask,
            blockSize=self.parameters.block_size,
            useHarrisDetector=self.parameters.is_harris_used,
            k=self.parameters.free_parameter,
        )
        if corners is None:
            keypoints = KeypointArray.empty()
        else:
            keypoints = KeypointArray.from_coordinates(np.asarray(corners, dtype=np.float32))
        return DetectionResult(
            method=self.parameters.method,
            keypoints=keypoints,
            descriptors=None,
        )

    def __str__(self) -> str:
        """
        Compact single-line summary.

        Returns
        -------
        str
            Corner cap and quality level.
        """
        return (
            "ShiTomasiDetector("
            f"max_corners={self.parameters.max_corners}, "
            f"quality_level={self.parameters.quality_level})"
        )
