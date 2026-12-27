from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from array_type import Float32Array
from parameter_validator import ParameterValidator

from ..image_processing import ChannelConverter
from ..matching import MatchedDetections
from ..type_alias import ImageArray
from .color import Color
from .layout import SideBySideLayout

DEFAULT_LINE_COLOR = Color(red=0, green=200, blue=0)
DEFAULT_POINT_COLOR = Color(red=255, green=0, blue=0)


@dataclass(frozen=True)
class MatchDrawer:
    """
    Draws the matches of a :class:`MatchedDetections` across a side-by-side canvas.

    The two images are composited onto one canvas and the gallery coordinates are
    offset by the layout, so the connecting lines are drawn from arrays without any
    per-match bookkeeping.

    Attributes
    ----------
    layout : SideBySideLayout
        Whether the second image sits to the right of or below the first.
    line_color : Color
        Colour of the connecting lines.
    point_color : Color
        Colour of the endpoint markers.
    thickness : int
        Stroke width in pixels.
    point_radius : int
        Endpoint marker radius in pixels.
    is_point_drawn : bool
        Whether to mark the matched keypoints as well as connect them.
    max_matches : int | None
        Optional cap on how many matches are drawn, keeping the closest. ``None`` draws
        every match.
    """

    layout: SideBySideLayout = SideBySideLayout.HORIZONTAL
    line_color: Color = DEFAULT_LINE_COLOR
    point_color: Color = DEFAULT_POINT_COLOR
    thickness: int = 1
    point_radius: int = 3
    is_point_drawn: bool = True
    max_matches: int | None = None

    def __post_init__(self) -> None:
        ParameterValidator.require_instances(SideBySideLayout, layout=self.layout)
        ParameterValidator.require_instances(
            Color, line_color=self.line_color, point_color=self.point_color
        )
        ParameterValidator.require_integers(
            thickness=self.thickness,
            point_radius=self.point_radius,
            max_matches=self.max_matches,
        )
        ParameterValidator.require_booleans(is_point_drawn=self.is_point_drawn)
        if self.thickness < 1:
            raise ValueError(f"thickness must be at least 1, got {self.thickness}")
        if self.point_radius < 1:
            raise ValueError(f"point_radius must be at least 1, got {self.point_radius}")
        if self.max_matches is not None and self.max_matches < 1:
            raise ValueError(f"max_matches must be at least 1 when set, got {self.max_matches}")

    def draw(
        self,
        query_image: ImageArray,
        gallery_image: ImageArray,
        matched: MatchedDetections,
    ) -> ImageArray:
        """
        Composite two images and connect their matched keypoints.

        Parameters
        ----------
        query_image : ImageArray
            Image the query detections came from.
        gallery_image : ImageArray
            Image the gallery detections came from.
        matched : MatchedDetections
            Matches to draw, in the two images' own coordinates.

        Returns
        -------
        ImageArray
            New three-channel canvas holding both images and the drawn matches.
        """
        canvas, offset = self._compose(query_image, gallery_image)
        drawn = matched if self.max_matches is None else matched.top_by_distance(self.max_matches)
        starts = np.rint(drawn.query_coordinates).astype(np.int32).tolist()
        ends = np.rint(drawn.gallery_coordinates + offset).astype(np.int32).tolist()
        for start, end in zip(starts, ends, strict=True):
            begin = (start[0], start[1])
            finish = (end[0], end[1])
            cv2.line(canvas, begin, finish, self.line_color.to_bgr(), self.thickness)
            if self.is_point_drawn:
                cv2.circle(canvas, begin, self.point_radius, self.point_color.to_bgr(), -1)
                cv2.circle(canvas, finish, self.point_radius, self.point_color.to_bgr(), -1)
        return canvas

    def _compose(
        self,
        query_image: ImageArray,
        gallery_image: ImageArray,
    ) -> tuple[ImageArray, Float32Array]:
        """
        Build the side-by-side canvas and the gallery coordinate offset.

        Parameters
        ----------
        query_image : ImageArray
            First image.
        gallery_image : ImageArray
            Second image.

        Returns
        -------
        tuple[ImageArray, Float32Array]
            Canvas holding both images, and the ``(dx, dy)`` to add to gallery
            coordinates.
        """
        query_canvas = ChannelConverter.to_bgr(query_image)
        gallery_canvas = ChannelConverter.to_bgr(gallery_image)
        query_height, query_width = query_canvas.shape[:2]
        gallery_height, gallery_width = gallery_canvas.shape[:2]

        match self.layout:
            case SideBySideLayout.HORIZONTAL:
                canvas = np.zeros(
                    (max(query_height, gallery_height), query_width + gallery_width, 3),
                    dtype=np.uint8,
                )
                canvas[:query_height, :query_width] = query_canvas
                canvas[:gallery_height, query_width:] = gallery_canvas
                offset = np.array([query_width, 0], dtype=np.float32)
            case SideBySideLayout.VERTICAL:
                canvas = np.zeros(
                    (query_height + gallery_height, max(query_width, gallery_width), 3),
                    dtype=np.uint8,
                )
                canvas[:query_height, :query_width] = query_canvas
                canvas[query_height:, :gallery_width] = gallery_canvas
                offset = np.array([0, query_height], dtype=np.float32)
        return canvas, offset
