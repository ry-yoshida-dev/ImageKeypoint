from enum import Enum

import cv2


class DistanceMetric(Enum):
    """
    Distance function used to compare two descriptors.

    Attributes
    ----------
    L2 : DistanceMetric
        Euclidean distance, for real-valued descriptors such as SIFT and KAZE.
    HAMMING : DistanceMetric
        Bit-difference count, for binary descriptors such as ORB, BRISK and AKAZE.
    """

    L2 = "l2"
    HAMMING = "hamming"

    @property
    def cv2_norm(self) -> int:
        """
        OpenCV norm constant matching this metric.

        Returns
        -------
        int
            Value accepted by ``cv2.BFMatcher`` and FLANN index descriptors.
        """
        match self:
            case DistanceMetric.L2:
                return cv2.NORM_L2
            case DistanceMetric.HAMMING:
                return cv2.NORM_HAMMING
