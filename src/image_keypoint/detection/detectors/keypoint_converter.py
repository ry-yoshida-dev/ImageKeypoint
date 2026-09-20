from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np

from ...keypoint_array import KeypointArray

RECORD_DTYPE = np.float64
ATTRIBUTE_COUNT = 7


class Cv2KeypointConverter:
    """
    One-shot conversion of OpenCV keypoints into column arrays.

    OpenCV hands back a sequence of ``cv2.KeyPoint`` objects. Reading an attribute from
    that sequence costs one Python call per keypoint, so a result that keeps the
    sequence pays that cost again on every attribute access. This converter pays it
    once, at detection time, after which every attribute is a NumPy column.

    OpenCV marks an undefined orientation with ``-1``. That sentinel is translated to
    ``nan`` here so that ``KeypointArray.is_angle_available`` answers correctly for the
    corner and blob detectors.

    This class is internal: ``cv2.KeyPoint`` never reaches the public API.
    """

    @staticmethod
    def to_keypoint_array(keypoints: Sequence[cv2.KeyPoint]) -> KeypointArray:
        """
        Convert an OpenCV keypoint sequence into a :class:`KeypointArray`.

        Parameters
        ----------
        keypoints : Sequence[cv2.KeyPoint]
            Keypoints as returned by ``cv2.Feature2D.detect`` or ``detectAndCompute``.

        Returns
        -------
        KeypointArray
            Array of the same length, with every attribute stored as a column and
            undefined orientations stored as ``nan``.
        """
        if len(keypoints) == 0:
            return KeypointArray.empty()
        records = np.fromiter(
            (
                value
                for keypoint in keypoints
                for value in (
                    keypoint.pt[0],
                    keypoint.pt[1],
                    keypoint.size,
                    keypoint.angle,
                    keypoint.response,
                    keypoint.octave,
                    keypoint.class_id,
                )
            ),
            dtype=RECORD_DTYPE,
            count=len(keypoints) * ATTRIBUTE_COUNT,
        ).reshape(-1, ATTRIBUTE_COUNT)
        angles = np.where(records[:, 3] < 0.0, np.nan, records[:, 3])
        return KeypointArray.from_coordinates(
            records[:, 0:2],
            sizes=records[:, 2],
            angles=angles,
            responses=records[:, 4],
            octaves=records[:, 5],
            class_ids=records[:, 6],
        )
