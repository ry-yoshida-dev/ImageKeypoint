from __future__ import annotations

from dataclasses import dataclass

import cv2
from array_type import Float32Array

from ...image_processing import ArrayNormalizer
from ...type_alias import ImageArray
from ..parameters import ShiTomasiParameters
from .corner_response import CornerResponseDetector


@dataclass(repr=False, eq=False)
class ShiTomasiDetector(CornerResponseDetector[ShiTomasiParameters]):
    """
    Shi-Tomasi corner detector built on ``cv2.cornerMinEigenVal``.

    The response is the smaller eigenvalue of the local autocorrelation matrix. That is
    the same quantity ``cv2.goodFeaturesToTrack`` ranks by, but taking the map directly
    keeps the score, so these corners arrive with a usable ``responses`` column instead
    of ``nan``.

    Attributes
    ----------
    parameters : ShiTomasiParameters
        Configuration of this detector.
    """

    parameters: ShiTomasiParameters

    def _compute_response(self, image: ImageArray) -> Float32Array:
        """
        Compute the minimum-eigenvalue corner response.

        Parameters
        ----------
        image : ImageArray
            Single-channel working image.

        Returns
        -------
        Float32Array
            Corner response with shape ``(H, W)``.
        """
        return ArrayNormalizer.to_float32(
            cv2.cornerMinEigenVal(
                image,
                blockSize=self.parameters.block_size,
                ksize=self.parameters.aperture_size,
            )
        )

    def __str__(self) -> str:
        """
        Compact single-line summary.

        Returns
        -------
        str
            Relative threshold and whether non-maximum suppression is on.
        """
        return (
            "ShiTomasiDetector("
            f"response_threshold={self.parameters.response_threshold}, "
            f"is_non_max_suppressed={self.parameters.is_non_max_suppressed})"
        )
