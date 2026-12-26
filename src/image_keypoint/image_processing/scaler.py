from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from array_type import UInt8Array
from parameter_validator import ParameterValidator

from ..type_alias import ImageArray, MaskArray
from .interpolation import Interpolation
from .normalizer import ArrayNormalizer

MASK_TRUE = 255


@dataclass(frozen=True)
class ImageScaler:
    """
    Uniform resize applied before detection or flow computation.

    Detection runs on the scaled working image and coordinates are mapped back to the
    input resolution with ``inverse_scale_factor``.

    Attributes
    ----------
    scale_factor : float
        Multiplier applied to both spatial dimensions. ``1.0`` disables scaling.
    interpolation : Interpolation
        Interpolation used for images. Masks always use nearest-neighbour sampling so
        that they stay binary.
    """

    scale_factor: float = 1.0
    interpolation: Interpolation = Interpolation.LINEAR

    def __post_init__(self) -> None:
        ParameterValidator.require_finite_numbers(scale_factor=self.scale_factor)
        ParameterValidator.require_instances(Interpolation, interpolation=self.interpolation)
        if self.scale_factor <= 0.0:
            raise ValueError(f"scale_factor must be positive, got {self.scale_factor}")

    @property
    def is_identity(self) -> bool:
        """
        Whether this scaler leaves its inputs untouched.

        Returns
        -------
        bool
            ``True`` when ``scale_factor`` is exactly ``1.0``.
        """
        return self.scale_factor == 1.0

    @property
    def inverse_scale_factor(self) -> float:
        """
        Multiplier that maps working-image coordinates back to the input image.

        Returns
        -------
        float
            Reciprocal of ``scale_factor``.
        """
        return 1.0 / self.scale_factor

    def scale_image(self, image: ImageArray) -> ImageArray:
        """
        Resize an image to the working resolution.

        Parameters
        ----------
        image : ImageArray
            Image with shape ``(H, W)`` or ``(H, W, C)``.

        Returns
        -------
        ImageArray
            Resized image, or ``image`` itself when this scaler is the identity.

        Raises
        ------
        ValueError
            If the scaled size would collapse to zero in either dimension.
        """
        if self.is_identity:
            return image
        return ArrayNormalizer.to_image(
            cv2.resize(
                image,
                self._scaled_size(image.shape[:2]),
                interpolation=self.interpolation.cv2_flag,
            )
        )

    def scale_mask(self, mask: MaskArray) -> UInt8Array:
        """
        Resize a mask to the working resolution and normalise it for OpenCV.

        Parameters
        ----------
        mask : MaskArray
            Mask with shape ``(H, W)``. Non-zero marks included pixels.

        Returns
        -------
        UInt8Array
            Mask with values ``0`` or ``255``, resized with nearest-neighbour sampling.
            The comparison is reinterpreted as ``uint8`` rather than selected with
            ``np.where``, which would build an ``int64`` intermediate eight times the
            size of the mask.

        Raises
        ------
        ValueError
            If the mask is not 2-D or the scaled size would collapse to zero.
        """
        if mask.ndim != 2:
            raise ValueError(f"mask must have shape (H, W), got {mask.shape}")
        normalized: UInt8Array = (mask != 0).view(np.uint8) * np.uint8(MASK_TRUE)
        if self.is_identity:
            return normalized
        return ArrayNormalizer.to_uint8(
            cv2.resize(
                normalized,
                self._scaled_size(mask.shape),
                interpolation=cv2.INTER_NEAREST,
            )
        )

    def _scaled_size(self, shape: tuple[int, ...]) -> tuple[int, int]:
        """
        Convert a spatial shape into the OpenCV ``(width, height)`` target size.

        Parameters
        ----------
        shape : tuple[int, ...]
            Leading ``(height, width)`` of the array being resized.

        Returns
        -------
        tuple[int, int]
            ``(width, height)`` of the working image.

        Raises
        ------
        ValueError
            If either scaled dimension rounds down to zero.
        """
        height, width = shape[0], shape[1]
        scaled_width = round(width * self.scale_factor)
        scaled_height = round(height * self.scale_factor)
        if scaled_width <= 0 or scaled_height <= 0:
            raise ValueError(
                f"scale_factor={self.scale_factor} collapses shape {(height, width)} "
                f"to {(scaled_height, scaled_width)}"
            )
        return scaled_width, scaled_height
