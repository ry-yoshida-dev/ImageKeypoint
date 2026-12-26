from __future__ import annotations

from enum import Enum

from ....feature2d import OpenCVNamespace


class AgastType(Enum):
    """
    Decision tree AGAST uses for its segment test.

    Attributes
    ----------
    AGAST_5_8 : AgastType
        Five contiguous pixels of an eight-pixel ring.
    AGAST_7_12D : AgastType
        Seven contiguous pixels of a diamond-shaped twelve-pixel ring.
    AGAST_7_12S : AgastType
        Seven contiguous pixels of a square-shaped twelve-pixel ring.
    OAST_9_16 : AgastType
        Nine contiguous pixels of a sixteen-pixel ring, using the optimal tree.
        OpenCV's default.
    """

    AGAST_5_8 = "agast_5_8"
    AGAST_7_12D = "agast_7_12d"
    AGAST_7_12S = "agast_7_12s"
    OAST_9_16 = "oast_9_16"

    @property
    def cv2_flag(self) -> int:
        """
        OpenCV constant for this decision tree.

        Returns
        -------
        int
            Value for the ``type`` argument of ``cv2.AgastFeatureDetector_create``.
        """
        match self:
            case AgastType.AGAST_5_8:
                return OpenCVNamespace.constant(
                    "AgastFeatureDetector_AGAST_5_8", "AGAST type AGAST_5_8"
                )
            case AgastType.AGAST_7_12D:
                return OpenCVNamespace.constant(
                    "AgastFeatureDetector_AGAST_7_12d", "AGAST type AGAST_7_12d"
                )
            case AgastType.AGAST_7_12S:
                return OpenCVNamespace.constant(
                    "AgastFeatureDetector_AGAST_7_12s", "AGAST type AGAST_7_12s"
                )
            case AgastType.OAST_9_16:
                return OpenCVNamespace.constant(
                    "AgastFeatureDetector_OAST_9_16", "AGAST type OAST_9_16"
                )
