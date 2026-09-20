from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from ...image_processing import ArrayNormalizer, Interpolation
from ...type_alias import BoolArray, Float32Array

FULL_TURN = 360.0


@dataclass(frozen=True)
class DenseFlowResult:
    """
    A per-pixel flow field.

    Attributes
    ----------
    flow : Float32Array
        Displacements with shape ``(H, W, 2)``, holding ``(dx, dy)`` per pixel in
        input-frame pixels.
    """

    flow: Float32Array

    def __post_init__(self) -> None:
        flow = np.ascontiguousarray(self.flow, dtype=np.float32)
        if flow.ndim != 3 or flow.shape[2] != 2:
            raise ValueError(f"flow must have shape (H, W, 2), got {flow.shape}")
        object.__setattr__(self, "flow", flow)

    @property
    def height(self) -> int:
        """
        Field height in pixels.

        Returns
        -------
        int
            First dimension of ``flow``.
        """
        return int(self.flow.shape[0])

    @property
    def width(self) -> int:
        """
        Field width in pixels.

        Returns
        -------
        int
            Second dimension of ``flow``.
        """
        return int(self.flow.shape[1])

    @property
    def horizontal(self) -> Float32Array:
        """
        Horizontal displacement per pixel.

        Returns
        -------
        Float32Array
            Channel view with shape ``(H, W)``.
        """
        return self.flow[:, :, 0]

    @property
    def vertical(self) -> Float32Array:
        """
        Vertical displacement per pixel.

        Returns
        -------
        Float32Array
            Channel view with shape ``(H, W)``.
        """
        return self.flow[:, :, 1]

    @property
    def magnitudes(self) -> Float32Array:
        """
        Displacement length per pixel.

        Returns
        -------
        Float32Array
            Array with shape ``(H, W)``.
        """
        return np.hypot(self.horizontal, self.vertical)

    @property
    def angles(self) -> Float32Array:
        """
        Displacement direction per pixel.

        Values are wrapped after the conversion to ``float32``, so a direction just
        short of a full turn cannot round up to ``360.0`` and leave the stated range.

        Returns
        -------
        Float32Array
            Array with shape ``(H, W)`` holding degrees in ``[0, 360)``, measured
            counterclockwise from the positive horizontal axis.
        """
        degrees = ArrayNormalizer.to_float32(
            np.rad2deg(np.arctan2(self.vertical, self.horizontal)) % FULL_TURN
        )
        return np.where(degrees >= np.float32(FULL_TURN), np.float32(0.0), degrees)

    @property
    def mean_displacement(self) -> Float32Array:
        """
        Average displacement over the whole field.

        Returns
        -------
        Float32Array
            Array with shape ``(2,)``.
        """
        return np.mean(self.flow, axis=(0, 1))

    def select(self, mask: BoolArray) -> Float32Array:
        """
        Gather the displacements of a region.

        Parameters
        ----------
        mask : BoolArray
            Mask with shape ``(H, W)``, ``True`` at the pixels to gather.

        Returns
        -------
        Float32Array
            Array with shape ``(K, 2)`` holding the displacements of the ``K`` selected
            pixels, in row-major order.

        Raises
        ------
        ValueError
            If the mask shape does not match the field.
        """
        if mask.shape != (self.height, self.width):
            raise ValueError(f"mask must have shape {(self.height, self.width)}, got {mask.shape}")
        return self.flow[mask]

    def sample(self, coordinates: Float32Array) -> Float32Array:
        """
        Read the flow at arbitrary sub-pixel positions.

        Parameters
        ----------
        coordinates : Float32Array
            Positions with shape ``(K, 2)`` holding ``(x, y)`` per row. Positions
            outside the field take the value of the nearest border pixel.

        Returns
        -------
        Float32Array
            Array with shape ``(K, 2)`` holding the bilinearly interpolated
            displacement at each position.

        Raises
        ------
        ValueError
            If ``coordinates`` does not have shape ``(K, 2)``.
        """
        if coordinates.ndim != 2 or coordinates.shape[1] != 2:
            raise ValueError(f"coordinates must have shape (K, 2), got {coordinates.shape}")
        if coordinates.shape[0] == 0:
            return np.empty((0, 2), dtype=np.float32)
        positions = np.ascontiguousarray(coordinates, dtype=np.float32)
        sampled = ArrayNormalizer.to_float32(
            cv2.remap(
                self.flow,
                positions[np.newaxis, :, 0],
                positions[np.newaxis, :, 1],
                interpolation=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
            )
        )
        return sampled.reshape(-1, 2)

    def resized_to(
        self,
        height: int,
        width: int,
        interpolation: Interpolation = Interpolation.LINEAR,
    ) -> DenseFlowResult:
        """
        Resample the field to another resolution, rescaling the vectors to match.

        Both the grid and the displacements are scaled, so the result describes the same
        motion expressed in the new pixel units. Horizontal and vertical components are
        scaled independently, which keeps the field correct for a non-uniform resize.

        Parameters
        ----------
        height : int
            Target height in pixels.
        width : int
            Target width in pixels.
        interpolation : Interpolation
            Interpolation used to resample the field.

        Returns
        -------
        DenseFlowResult
            Field at the target resolution. ``self`` is returned when the resolution is
            already correct.

        Raises
        ------
        ValueError
            If either target dimension is not positive.
        """
        if height <= 0 or width <= 0:
            raise ValueError(f"height and width must be positive, got {(height, width)}")
        if (height, width) == (self.height, self.width):
            return self
        resampled = ArrayNormalizer.to_float32(
            cv2.resize(
                self.flow,
                (width, height),
                interpolation=interpolation.cv2_flag,
            )
        )
        resampled[:, :, 0] *= np.float32(width / self.width)
        resampled[:, :, 1] *= np.float32(height / self.height)
        return DenseFlowResult(flow=resampled)

    def __str__(self) -> str:
        """
        Compact single-line summary.

        Returns
        -------
        str
            Field shape and mean displacement length.
        """
        return (
            f"DenseFlowResult(shape=({self.height}, {self.width}), "
            f"mean_magnitude={float(np.mean(self.magnitudes)):.3f})"
        )
