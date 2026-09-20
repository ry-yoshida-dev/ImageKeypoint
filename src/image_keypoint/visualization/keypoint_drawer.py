from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from ..image_processing import GrayscaleConverter
from ..keypoint_array import KeypointArray
from ..type_alias import ColorBGR, ImageArray

DEFAULT_KEYPOINT_COLOR: ColorBGR = (0, 255, 0)


@dataclass(frozen=True)
class KeypointDrawer:
    """
    Draws a :class:`KeypointArray` onto a copy of an image.

    Radius and orientation are taken from the keypoint columns when the detector
    measured them and fall back to ``fallback_radius`` and no orientation line when it
    did not, so a corner detector and a scale-aware feature detector can both be drawn
    without the caller checking which is which.

    Attributes
    ----------
    color : ColorBGR
        Marker colour as ``(blue, green, red)``.
    thickness : int
        Stroke width in pixels.
    fallback_radius : int
        Marker radius used when the keypoints carry no size.
    is_size_drawn : bool
        Whether to scale each marker by the keypoint's own size.
    is_angle_drawn : bool
        Whether to draw a radial line showing each keypoint's orientation.
    """

    color: ColorBGR = DEFAULT_KEYPOINT_COLOR
    thickness: int = 1
    fallback_radius: int = 3
    is_size_drawn: bool = True
    is_angle_drawn: bool = True

    def __post_init__(self) -> None:
        if self.thickness < 1:
            raise ValueError(f"thickness must be at least 1, got {self.thickness}")
        if self.fallback_radius < 1:
            raise ValueError(f"fallback_radius must be at least 1, got {self.fallback_radius}")

    def draw(self, image: ImageArray, keypoints: KeypointArray) -> ImageArray:
        """
        Draw keypoints onto a colour copy of an image.

        Parameters
        ----------
        image : ImageArray
            Background image with shape ``(H, W)`` or ``(H, W, C)``.
        keypoints : KeypointArray
            Keypoints to draw, in the image's own coordinates.

        Returns
        -------
        ImageArray
            New three-channel image with the keypoints drawn. The input is not modified.
        """
        canvas = GrayscaleConverter.to_bgr(image).copy()
        if keypoints.is_empty:
            return canvas
        centers = np.rint(keypoints.coordinates).astype(np.int32)
        radii = self._radii(keypoints)
        for index in range(keypoints.count):
            center = (int(centers[index, 0]), int(centers[index, 1]))
            cv2.circle(canvas, center, int(radii[index]), self.color, self.thickness)
        if self.is_angle_drawn and keypoints.is_angle_available:
            self._draw_orientations(canvas, keypoints, radii)
        return canvas

    def _radii(self, keypoints: KeypointArray) -> np.ndarray:
        """
        Marker radius per keypoint.

        Parameters
        ----------
        keypoints : KeypointArray
            Keypoints being drawn.

        Returns
        -------
        np.ndarray
            Integer radii with shape ``(N,)``, at least one pixel each.
        """
        if not self.is_size_drawn or not keypoints.is_size_available:
            return np.full(keypoints.count, self.fallback_radius, dtype=np.int32)
        radii = np.where(
            np.isnan(keypoints.sizes),
            float(self.fallback_radius),
            keypoints.sizes / 2.0,
        )
        return np.maximum(np.rint(radii), 1.0).astype(np.int32)

    def _draw_orientations(
        self,
        canvas: ImageArray,
        keypoints: KeypointArray,
        radii: np.ndarray,
    ) -> None:
        """
        Draw a radial line per oriented keypoint.

        Parameters
        ----------
        canvas : ImageArray
            Three-channel image drawn on in place.
        keypoints : KeypointArray
            Keypoints being drawn.
        radii : np.ndarray
            Marker radii with shape ``(N,)``.
        """
        is_oriented = ~np.isnan(keypoints.angles)
        radians = np.deg2rad(keypoints.angles[is_oriented])
        starts = np.rint(keypoints.coordinates[is_oriented]).astype(np.int32)
        offsets = np.stack([np.cos(radians), np.sin(radians)], axis=-1)
        ends = np.rint(
            keypoints.coordinates[is_oriented] + offsets * radii[is_oriented, np.newaxis]
        ).astype(np.int32)
        for index in range(starts.shape[0]):
            cv2.line(
                canvas,
                (int(starts[index, 0]), int(starts[index, 1])),
                (int(ends[index, 0]), int(ends[index, 1])),
                self.color,
                self.thickness,
            )
