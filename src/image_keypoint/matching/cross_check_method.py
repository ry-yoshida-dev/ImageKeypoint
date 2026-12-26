from __future__ import annotations

from enum import Enum


class CrossCheckMethod(Enum):
    """
    How the gallery-to-query pass of a cross check agrees with a match.

    Attributes
    ----------
    MUTUAL_NEAREST : CrossCheckMethod
        The gallery descriptor's nearest query descriptor is the match's query, as in
        ``cv2.BFMatcher(..., crossCheck=True)``. The default.
    MUTUAL_RATIO_TEST : CrossCheckMethod
        The gallery-to-query pass is reduced like the forward one, by the ratio test
        when it is enabled, and keeps the match: a gallery descriptor with two nearly
        equal query neighbours rejects the match, as in COLMAP's cross check. Fewer
        but more reliable matches, such as between images of repetitive texture or
        with little overlap. Without the ratio test it is the same as
        ``MUTUAL_NEAREST``.
    """

    MUTUAL_NEAREST = "mutual_nearest"
    MUTUAL_RATIO_TEST = "mutual_ratio_test"
