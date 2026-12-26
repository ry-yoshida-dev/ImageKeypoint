from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from array_type import Int32Array
from parameter_validator import ParameterValidator

from ..image_processing import GrayscaleConverter
from ..keypoint_array import KeypointArray
from ..type_alias import ImageArray
from .color import Color

DEFAULT_KEYPOINT_COLOR = Color(red=0, green=255, blue=0)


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
    color : Color
        Marker colour.
    thickness : int
        Stroke width in pixels.
    fallback_radius : int
        Marker radius used when the keypoints carry no size.
    is_size_drawn : bool
        Whether to scale each marker by the keypoint's own size.
    is_angle_drawn : bool
        Whether to draw a radial line showing each keypoint's orientation.
    """

    color: Color = DEFAULT_KEYPOINT_COLOR
    thickness: int = 1
    fallback_radius: int = 3
    is_size_drawn: bool = True
    is_angle_drawn: bool = True

    def __post_init__(self) -> None:
        ParameterValidator.require_instances(Color, color=self.color)
        ParameterValidator.require_integers(
            thickness=self.thickness, fallback_radius=self.fallback_radius
        )
        ParameterValidator.require_booleans(
            is_size_drawn=self.is_size_drawn, is_angle_drawn=self.is_angle_drawn
        )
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
        centers = np.rint(keypoints.coordinates).astype(np.int32).tolist()
        radii = self._radii(keypoints)
        for center, radius in zip(centers, radii.tolist(), strict=True):
            cv2.circle(canvas, (center[0], center[1]), radius, self.color.to_bgr(), self.thickness)
        if self.is_angle_drawn and keypoints.is_angle_available:
            self._draw_orientations(canvas, keypoints, radii)
        return canvas

    def _radii(self, keypoints: KeypointArray) -> Int32Array:
        """
        Marker radius per keypoint.

        Parameters
        ----------
        keypoints : KeypointArray
            Keypoints being drawn.

        Returns
        -------
        Int32Array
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
        radii: Int32Array,
    ) -> None:
        """
        Draw a radial line per oriented keypoint.

        Parameters
        ----------
        canvas : ImageArray
            Three-channel image drawn on in place.
        keypoints : KeypointArray
            Keypoints being drawn.
        radii : Int32Array
            Marker radii with shape ``(N,)``.
        """
        is_oriented = ~np.isnan(keypoints.angles)
        radians = np.deg2rad(keypoints.angles[is_oriented])
        starts = np.rint(keypoints.coordinates[is_oriented]).astype(np.int32).tolist()
        offsets = np.stack([np.cos(radians), np.sin(radians)], axis=-1)
        ends = (
            np.rint(keypoints.coordinates[is_oriented] + offsets * radii[is_oriented, np.newaxis])
            .astype(np.int32)
            .tolist()
        )
        for start, end in zip(starts, ends, strict=True):
            cv2.line(
                canvas,
                (start[0], start[1]),
                (end[0], end[1]),
                self.color.to_bgr(),
                self.thickness,
            )
