from __future__ import annotations

from enum import Enum

from ....feature2d import OpenCVNamespace


class FastType(Enum):
    """
    Segment-test neighbourhood FAST examines around each candidate pixel.

    Attributes
    ----------
    TYPE_5_8 : FastType
        Five contiguous pixels of an eight-pixel ring. The loosest and fastest test.
    TYPE_7_12 : FastType
        Seven contiguous pixels of a twelve-pixel ring.
    TYPE_9_16 : FastType
        Nine contiguous pixels of a sixteen-pixel ring. OpenCV's default.
    """

    TYPE_5_8 = "5_8"
    TYPE_7_12 = "7_12"
    TYPE_9_16 = "9_16"

    @property
    def cv2_flag(self) -> int:
        """
        OpenCV constant for this neighbourhood.

        Returns
        -------
        int
            Value for the ``type`` argument of ``cv2.FastFeatureDetector_create``.
        """
        match self:
            case FastType.TYPE_5_8:
                return OpenCVNamespace.constant("FastFeatureDetector_TYPE_5_8", "FAST type 5_8")
            case FastType.TYPE_7_12:
                return OpenCVNamespace.constant("FastFeatureDetector_TYPE_7_12", "FAST type 7_12")
            case FastType.TYPE_9_16:
                return OpenCVNamespace.constant("FastFeatureDetector_TYPE_9_16", "FAST type 9_16")
