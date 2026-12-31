from __future__ import annotations

from enum import Enum

from .....detection import DetectionMethod


class LightGlueModel(Enum):
    """
    Published LightGlue weights, one per kind of keypoint.

    Attributes
    ----------
    ALIKED : LightGlueModel
        For ALIKED, trained on ``AlikedModel.N16``.
    DISK : LightGlueModel
        For DISK, trained on ``DiskModel.DEPTH``.
    SIFT : LightGlueModel
        For SIFT with ``SiftDescriptorNormalization.ROOT``. Also reads the size and
        orientation of the keypoints.
    """

    ALIKED = "aliked_lightglue"
    DISK = "disk_lightglue"
    SIFT = "sift_lightglue"

    @property
    def detection_method(self) -> DetectionMethod:
        """
        Detector whose keypoints the weights were trained on.

        Returns
        -------
        DetectionMethod
            The method of the same name.
        """
        match self:
            case LightGlueModel.ALIKED:
                return DetectionMethod.ALIKED
            case LightGlueModel.DISK:
                return DetectionMethod.DISK
            case LightGlueModel.SIFT:
                return DetectionMethod.SIFT

    @property
    def is_scale_and_orientation_used(self) -> bool:
        """
        Whether the network reads the size and orientation of the keypoints.

        Returns
        -------
        bool
            ``True`` for ``SIFT``.
        """
        return self is LightGlueModel.SIFT
