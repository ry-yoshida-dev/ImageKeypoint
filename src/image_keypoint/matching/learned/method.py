from __future__ import annotations

from enum import Enum


class LearnedMatchingMethod(Enum):
    """
    Neural networks that match the keypoints of two images.

    Attributes
    ----------
    LIGHT_GLUE : LearnedMatchingMethod
        Attention over both keypoint sets that stops early on easy pairs. Has weights for
        ALIKED, DISK and SIFT keypoints.
    LOMA : LearnedMatchingMethod
        The same architecture trained on far more data, in several sizes, for DaD keypoints
        with DeDoDe descriptors.
    """

    LIGHT_GLUE = "light_glue"
    LOMA = "loma"
