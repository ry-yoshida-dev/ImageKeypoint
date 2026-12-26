from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from parameter_validator import ParameterValidator

from ..flow import SparseFlowResult
from ..image_processing import GrayscaleConverter
from ..type_alias import ImageArray
from .color import Color

DEFAULT_TRACK_COLOR = Color(red=0, green=220, blue=0)
DEFAULT_LOST_COLOR = Color(red=220, green=0, blue=0)


@dataclass(frozen=True)
class SparseFlowDrawer:
    """
    Draws sparse tracks as arrows on a copy of a frame.

    Successful tracks are drawn as arrows from the source to the target position, and
    keypoints the tracker lost are marked in place, so a frame shows both what moved and
    what was dropped.

    Attributes
    ----------
    track_color : Color
        Arrow colour for successful tracks.
    lost_color : Color
        Marker colour for lost keypoints.
    thickness : int
        Stroke width in pixels.
    arrow_tip_ratio : float
        Arrowhead length as a fraction of the arrow's own length.
    is_lost_drawn : bool
        Whether to mark the keypoints the tracker lost.
    magnification : float
        Multiplier applied to each displacement when drawing. Values above ``1.0`` make
        small motion visible without changing the result itself.
    """

    track_color: Color = DEFAULT_TRACK_COLOR
    lost_color: Color = DEFAULT_LOST_COLOR
    thickness: int = 1
    arrow_tip_ratio: float = 0.3
    is_lost_drawn: bool = True
    magnification: float = 1.0

    def __post_init__(self) -> None:
        ParameterValidator.require_instances(
            Color, track_color=self.track_color, lost_color=self.lost_color
        )
        ParameterValidator.require_integers(thickness=self.thickness)
        ParameterValidator.require_open_unit_interval(arrow_tip_ratio=self.arrow_tip_ratio)
        ParameterValidator.require_booleans(is_lost_drawn=self.is_lost_drawn)
        ParameterValidator.require_finite_numbers(magnification=self.magnification)
        if self.thickness < 1:
            raise ValueError(f"thickness must be at least 1, got {self.thickness}")
        if self.magnification <= 0.0:
            raise ValueError(f"magnification must be positive, got {self.magnification}")

    def draw(self, image: ImageArray, result: SparseFlowResult) -> ImageArray:
        """
        Draw tracks onto a colour copy of a frame.

        Parameters
        ----------
        image : ImageArray
            Background frame with shape ``(H, W)`` or ``(H, W, C)``, normally the source
            frame of the tracking run.
        result : SparseFlowResult
            Tracking outcome to draw, in the frame's own coordinates.

        Returns
        -------
        ImageArray
            New three-channel image with the tracks drawn. The input is not modified.
        """
        canvas = GrayscaleConverter.to_bgr(image).copy()
        if result.count == 0:
            return canvas

        tracked = result.tracked()
        starts = np.rint(tracked.source_coordinates).astype(np.int32).tolist()
        ends = (
            np.rint(
                tracked.source_coordinates + tracked.displacements * np.float32(self.magnification)
            )
            .astype(np.int32)
            .tolist()
        )
        for start, end in zip(starts, ends, strict=True):
            cv2.arrowedLine(
                canvas,
                (start[0], start[1]),
                (end[0], end[1]),
                self.track_color.to_bgr(),
                self.thickness,
                tipLength=self.arrow_tip_ratio,
            )
        if self.is_lost_drawn:
            self._draw_lost(canvas, result)
        return canvas

    def _draw_lost(self, canvas: ImageArray, result: SparseFlowResult) -> None:
        """
        Mark the keypoints the tracker failed on.

        Parameters
        ----------
        canvas : ImageArray
            Three-channel image drawn on in place.
        result : SparseFlowResult
            Tracking outcome holding the failures.
        """
        lost = result.select(~result.is_tracked)
        centers = np.rint(lost.source_coordinates).astype(np.int32).tolist()
        for center in centers:
            cv2.drawMarker(
                canvas,
                (center[0], center[1]),
                self.lost_color.to_bgr(),
                markerType=cv2.MARKER_TILTED_CROSS,
                markerSize=6,
                thickness=self.thickness,
            )
