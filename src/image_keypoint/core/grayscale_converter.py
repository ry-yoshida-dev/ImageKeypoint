from __future__ import annotations

import cv2
import numpy as np

from .array_normalizer import ArrayNormalizer
from .type_alias import ImageArray


class GrayscaleConverter:
    """Channel conversions required by single-channel and colour OpenCV backends."""

    @staticmethod
    def to_grayscale(image: ImageArray) -> ImageArray:
        """
        Reduce an image to a single channel.

        Parameters
        ----------
        image : ImageArray
            Image with shape ``(H, W)``, or ``(H, W, C)`` with 1, 3 or 4 channels.

        Returns
        -------
        ImageArray
            Image with shape ``(H, W)``. The input is returned unchanged when it is
            already single-channel and 2-D.

        Raises
        ------
        ValueError
            If the rank or channel count is unsupported.
        """
        if image.ndim == 2:
            return image
        if image.ndim != 3:
            raise ValueError(f"image must have shape (H, W) or (H, W, C), got {image.shape}")
        match image.shape[2]:
            case 1:
                return np.ascontiguousarray(image[:, :, 0])
            case 3:
                return ArrayNormalizer.to_image(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
            case 4:
                return ArrayNormalizer.to_image(cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY))
            case channel_count:
                raise ValueError(
                    f"unsupported channel count for grayscale conversion: {channel_count}"
                )

    @staticmethod
    def to_bgr(image: ImageArray) -> ImageArray:
        """
        Expand an image to three colour channels.

        Parameters
        ----------
        image : ImageArray
            Image with shape ``(H, W)``, or ``(H, W, C)`` with 1, 3 or 4 channels.

        Returns
        -------
        ImageArray
            Image with shape ``(H, W, 3)``. The input is returned unchanged when it is
            already three-channel.

        Raises
        ------
        ValueError
            If the rank or channel count is unsupported.
        """
        if image.ndim == 2:
            return ArrayNormalizer.to_image(cv2.cvtColor(image, cv2.COLOR_GRAY2BGR))
        if image.ndim != 3:
            raise ValueError(f"image must have shape (H, W) or (H, W, C), got {image.shape}")
        match image.shape[2]:
            case 1:
                return ArrayNormalizer.to_image(cv2.cvtColor(image[:, :, 0], cv2.COLOR_GRAY2BGR))
            case 3:
                return image
            case 4:
                return ArrayNormalizer.to_image(cv2.cvtColor(image, cv2.COLOR_BGRA2BGR))
            case channel_count:
                raise ValueError(f"unsupported channel count for BGR conversion: {channel_count}")
