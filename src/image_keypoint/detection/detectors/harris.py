from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from ...image_processing import ArrayNormalizer, GrayscaleConverter
from ...keypoint_array import KeypointArray
from ...type_alias import Float32Array, ImageArray, UInt8Array
from ..detector import Detector
from ..parameters import HarrisParameters
from ..result import DetectionResult


@dataclass(repr=False, eq=False)
class HarrisDetector(Detector[HarrisParameters]):
    """
    Harris corner detector built on ``cv2.cornerHarris``.

    The corner response map is thresholded relative to its own maximum and, by default,
    reduced to local maxima, so a corner yields one keypoint rather than a cluster of
    adjacent pixels. Each keypoint carries its corner response, which makes
    ``max_keypoints`` and ``top_by_response`` meaningful.

    Attributes
    ----------
    parameters : HarrisParameters
        Configuration of this detector.
    """

    parameters: HarrisParameters

    def _detect_prepared(
        self,
        image: ImageArray,
        mask: UInt8Array | None,
    ) -> DetectionResult:
        """
        Threshold the Harris response of a prepared image.

        Parameters
        ----------
        image : ImageArray
            Working image at detection resolution. Colour input is reduced to grayscale.
        mask : UInt8Array | None
            Working mask. Rejected pixels are excluded before thresholding, so they
            cannot raise the maximum used for the relative threshold.

        Returns
        -------
        DetectionResult
            Corner keypoints in working-image coordinates, carrying their response.
            Descriptors are always ``None``.
        """
        response = ArrayNormalizer.to_float32(
            cv2.cornerHarris(
                GrayscaleConverter.to_grayscale(image),
                blockSize=self.parameters.block_size,
                ksize=self.parameters.aperture_size,
                k=self.parameters.free_parameter,
            )
        )
        is_corner = self._select_corners(response, mask)
        rows, columns = np.nonzero(is_corner)
        coordinates = np.stack([columns, rows], axis=-1).astype(np.float32)
        return DetectionResult(
            method=self.parameters.method,
            keypoints=KeypointArray.from_coordinates(
                coordinates,
                responses=response[rows, columns],
            ),
            descriptors=None,
        )

    def _select_corners(
        self,
        response: Float32Array,
        mask: UInt8Array | None,
    ) -> np.ndarray:
        """
        Turn a corner response map into a boolean corner map.

        Parameters
        ----------
        response : Float32Array
            Corner response with shape ``(H, W)``.
        mask : UInt8Array | None
            Working mask with shape ``(H, W)``, or ``None``.

        Returns
        -------
        np.ndarray
            Boolean map with shape ``(H, W)``, ``True`` at accepted corners.
        """
        allowed = response if mask is None else np.where(mask != 0, response, -np.inf)
        strongest = float(np.max(allowed)) if allowed.size != 0 else 0.0
        if not np.isfinite(strongest) or strongest <= 0.0:
            return np.zeros(response.shape, dtype=np.bool_)
        is_corner = allowed > self.parameters.response_threshold * strongest
        if not self.parameters.is_non_max_suppressed:
            return is_corner
        window = self.parameters.non_max_window_size
        local_maximum = cv2.dilate(
            response,
            np.ones((window, window), dtype=np.uint8),
        )
        return is_corner & (response >= local_maximum)

    def __str__(self) -> str:
        """
        Compact single-line summary.

        Returns
        -------
        str
            Relative threshold and whether non-maximum suppression is on.
        """
        return (
            "HarrisDetector("
            f"response_threshold={self.parameters.response_threshold}, "
            f"is_non_max_suppressed={self.parameters.is_non_max_suppressed})"
        )
