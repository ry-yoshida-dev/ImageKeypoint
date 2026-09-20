from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .type_alias import Float32Array

UNKNOWN_ATTRIBUTE = float("nan")
UNKNOWN_INDEX = -1


@dataclass(frozen=True)
class Keypoint:
    """
    A single keypoint, produced by indexing a :class:`KeypointArray` with an integer.

    Attributes that a detector does not provide are ``nan`` rather than a sentinel
    number, so that they propagate through arithmetic instead of being mistaken for
    measurements.

    Attributes
    ----------
    x : float
        Horizontal position in pixels.
    y : float
        Vertical position in pixels.
    size : float
        Feature diameter in pixels, or ``nan`` when the detector has no notion of scale.
    angle : float
        Orientation in degrees, or ``nan`` when the detector is not rotation aware.
    response : float
        Detector strength, or ``nan`` when the detector does not report one.
    octave : int
        Pyramid level the keypoint was found on, or ``-1`` when unknown.
    class_id : int
        Caller-defined grouping label, or ``-1`` when unassigned.
    """

    x: float
    y: float
    size: float = UNKNOWN_ATTRIBUTE
    angle: float = UNKNOWN_ATTRIBUTE
    response: float = UNKNOWN_ATTRIBUTE
    octave: int = UNKNOWN_INDEX
    class_id: int = UNKNOWN_INDEX

    @property
    def coordinates(self) -> Float32Array:
        """
        Position as an array.

        Returns
        -------
        Float32Array
            Array of shape ``(2,)`` holding ``(x, y)``.
        """
        return np.array([self.x, self.y], dtype=np.float32)

    @property
    def is_size_known(self) -> bool:
        """
        Whether this keypoint carries a scale measurement.

        Returns
        -------
        bool
            ``False`` when ``size`` is ``nan``.
        """
        return not math.isnan(self.size)

    @property
    def is_angle_known(self) -> bool:
        """
        Whether this keypoint carries an orientation measurement.

        Returns
        -------
        bool
            ``False`` when ``angle`` is ``nan``.
        """
        return not math.isnan(self.angle)

    @property
    def is_response_known(self) -> bool:
        """
        Whether this keypoint carries a detector strength.

        Returns
        -------
        bool
            ``False`` when ``response`` is ``nan``.
        """
        return not math.isnan(self.response)

    def __str__(self) -> str:
        """
        Compact single-line summary.

        Returns
        -------
        str
            Position and, when known, size and angle.
        """
        description = f"Keypoint(x={self.x:.2f}, y={self.y:.2f}"
        if self.is_size_known:
            description += f", size={self.size:.2f}"
        if self.is_angle_known:
            description += f", angle={self.angle:.1f}"
        return description + ")"
