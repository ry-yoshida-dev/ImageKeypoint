from __future__ import annotations

from dataclasses import dataclass

import cv2
from array_type import Float32Array

from ...image_processing import ArrayNormalizer
from ...type_alias import ImageArray
from ..parameters import HarrisParameters
from .corner_response import CornerResponseDetector


@dataclass(repr=False, eq=False)
class HarrisDetector(CornerResponseDetector[HarrisParameters]):
    """
    Harris corner detector built on ``cv2.cornerHarris``.

    The response is ``det(M) - k * trace(M) ** 2`` for the local autocorrelation matrix
    ``M``. Thresholding, non-maximum suppression and keypoint extraction are shared with
    :class:`ShiTomasiDetector` through :class:`CornerResponseDetector`.

    Attributes
    ----------
    parameters : HarrisParameters
        Configuration of this detector.
    """

    parameters: HarrisParameters

    def _compute_response(self, image: ImageArray) -> Float32Array:
        """
        Compute the Harris corner response.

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
            cv2.cornerHarris(
                image,
                blockSize=self.parameters.block_size,
                ksize=self.parameters.aperture_size,
                k=self.parameters.free_parameter,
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
            "HarrisDetector("
            f"response_threshold={self.parameters.response_threshold}, "
            f"is_non_max_suppressed={self.parameters.is_non_max_suppressed})"
        )
