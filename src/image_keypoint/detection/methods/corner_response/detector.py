from __future__ import annotations

from abc import abstractmethod
from dataclasses import dataclass

import cv2
import numpy as np
from array_type import BoolArray, Float32Array, UInt8Array

from ....image_processing import GrayscaleConverter
from ....keypoint_array import KeypointArray
from ....type_alias import ImageArray
from ...detector import Detector
from ...result import DetectionResult
from .parameter import CornerResponseParameters


@dataclass(repr=False, eq=False)
class CornerResponseDetector[ParametersT: CornerResponseParameters](Detector[ParametersT]):
    """
    Base class for the detectors that score every pixel and then extract corners.

    The subclass supplies a dense response map; everything after it is shared. The map
    is thresholded relative to its own strongest value, reduced to local maxima so that
    one corner yields one keypoint rather than a cluster, and the surviving pixels
    become keypoints carrying their own response.

    Keeping the response is the point of this path. A detector that hands back corners
    without scores cannot honour ``max_keypoints`` meaningfully, and leaves
    ``KeypointArray.sorted_by_response`` with nothing to sort by.
    """

    @abstractmethod
    def _compute_response(self, image: ImageArray) -> Float32Array:
        """
        Score every pixel of a grayscale image.

        Parameters
        ----------
        image : ImageArray
            Single-channel working image.

        Returns
        -------
        Float32Array
            Corner response with shape ``(H, W)``. Larger is more corner-like.
        """

    def _detect_prepared(
        self,
        image: ImageArray,
        mask: UInt8Array | None,
    ) -> DetectionResult:
        """
        Extract corners from this detector's response map.

        Parameters
        ----------
        image : ImageArray
            Working image at detection resolution. Colour input is reduced to grayscale.
        mask : UInt8Array | None
            Working mask. Rejected pixels are excluded before thresholding, so they can
            neither raise the maximum used for the relative threshold nor suppress a
            corner that survives inside the mask. The exclusion is one ``np.where`` pass
            rather than a copy followed by a scatter, which for a full-resolution
            response map is several times cheaper.

        Returns
        -------
        DetectionResult
            Corner keypoints in working-image coordinates, carrying their response.
            Descriptors are always ``None``.
        """
        response = self._compute_response(GrayscaleConverter.to_grayscale(image))
        allowed = response
        if mask is not None:
            allowed = np.where(mask, response, np.float32(-np.inf))
        is_corner = self._select_corners(allowed)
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

    def _select_corners(self, allowed: Float32Array) -> BoolArray:
        """
        Turn a masked corner response map into a boolean corner map.

        Parameters
        ----------
        allowed : Float32Array
            Corner response with shape ``(H, W)``, already set to ``-inf`` wherever the
            mask rejects the pixel.

        Returns
        -------
        BoolArray
            Boolean map with shape ``(H, W)``, ``True`` at accepted corners.
        """
        strongest = float(np.max(allowed)) if allowed.size != 0 else 0.0
        if not np.isfinite(strongest) or strongest <= 0.0:
            return np.zeros(allowed.shape, dtype=np.bool_)
        is_corner: BoolArray = allowed > self.parameters.response_threshold * strongest
        if not self.parameters.is_non_max_suppressed:
            return is_corner
        window = self.parameters.non_max_window_size
        local_maximum = cv2.dilate(
            np.ascontiguousarray(allowed, dtype=np.float32),
            cv2.getStructuringElement(cv2.MORPH_RECT, (window, window)),
        )
        return is_corner & (allowed >= local_maximum)
