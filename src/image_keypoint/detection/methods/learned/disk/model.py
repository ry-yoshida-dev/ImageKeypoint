from __future__ import annotations

from enum import Enum


class DiskModel(Enum):
    """
    Published DISK weights, which differ in the supervision they were trained with.

    Attributes
    ----------
    DEPTH : DiskModel
        Trained with depth maps. More precise, with fewer keypoints where structure from
        motion has no depth, such as thin structures and object edges. The weights LightGlue
        was trained on.
    EPIPOLAR : DiskModel
        Trained with epipolar geometry. Less precise, with keypoints everywhere.
    """

    DEPTH = "disk_depth"
    EPIPOLAR = "disk_epipolar"
