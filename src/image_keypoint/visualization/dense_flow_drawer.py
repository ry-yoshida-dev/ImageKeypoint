from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from array_type import UInt8Array
from parameter_validator import ParameterValidator

from ..flow import DenseFlowResult
from ..image_processing import ArrayNormalizer
from ..type_alias import ImageArray

HUE_RANGE = 180.0
FULL_TURN = 360.0
MAX_CHANNEL = 255


@dataclass(frozen=True)
class DenseFlowDrawer:
    """
    Renders a dense flow field as a colour image.

    Direction becomes hue and displacement length becomes brightness, the conventional
    optical flow colour wheel. The whole image is produced by array arithmetic and one
    colour space conversion.

    Attributes
    ----------
    max_magnitude : float | None
        Displacement length mapped to full brightness. ``None`` normalises against the
        largest length in the field, which makes each frame self-scaling; give a fixed
        value to keep brightness comparable across a sequence.
    """

    max_magnitude: float | None = None

    def __post_init__(self) -> None:
        if self.max_magnitude is not None:
            ParameterValidator.require_finite_numbers(max_magnitude=self.max_magnitude)
        if self.max_magnitude is not None and self.max_magnitude <= 0.0:
            raise ValueError(f"max_magnitude must be positive when set, got {self.max_magnitude}")

    def draw(self, result: DenseFlowResult) -> ImageArray:
        """
        Render a flow field.

        Parameters
        ----------
        result : DenseFlowResult
            Field to render.

        Returns
        -------
        ImageArray
            Three-channel BGR image with the same spatial shape as the field.
        """
        polar = result.to_polar()
        reference = self._reference_magnitude(polar.magnitudes)
        hsv: UInt8Array = np.empty((result.height, result.width, 3), dtype=np.uint8)
        hsv[:, :, 0] = (polar.angles * (HUE_RANGE / FULL_TURN)).astype(np.uint8)
        hsv[:, :, 1] = MAX_CHANNEL
        hsv[:, :, 2] = np.clip(
            polar.magnitudes * (MAX_CHANNEL / reference),
            0.0,
            MAX_CHANNEL,
        ).astype(np.uint8)
        return ArrayNormalizer.to_image(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR))

    def _reference_magnitude(self, magnitudes: np.ndarray) -> float:
        """
        Displacement length that maps to full brightness.

        Parameters
        ----------
        magnitudes : np.ndarray
            Displacement lengths with shape ``(H, W)``.

        Returns
        -------
        float
            The configured maximum, or the field's own maximum, never zero.
        """
        if self.max_magnitude is not None:
            return self.max_magnitude
        largest = float(np.max(magnitudes)) if magnitudes.size != 0 else 0.0
        return largest if largest > 0.0 else 1.0
