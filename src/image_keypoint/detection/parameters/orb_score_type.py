from __future__ import annotations

from enum import Enum

from ..cv2_lookup import Cv2Lookup


class OrbScoreType(Enum):
    """
    Measure ORB ranks its candidate keypoints by.

    Attributes
    ----------
    HARRIS : OrbScoreType
        Harris corner response. Slower but better at ordering corners by quality.
    FAST : OrbScoreType
        FAST segment-test score. Faster, and the ordering is coarser.
    """

    HARRIS = "harris"
    FAST = "fast"

    @property
    def cv2_flag(self) -> int:
        """
        OpenCV constant for this score type.

        Returns
        -------
        int
            Value for the ``scoreType`` argument of ``cv2.ORB_create``.
        """
        match self:
            case OrbScoreType.HARRIS:
                return Cv2Lookup.constant("ORB_HARRIS_SCORE", "ORB Harris score")
            case OrbScoreType.FAST:
                return Cv2Lookup.constant("ORB_FAST_SCORE", "ORB FAST score")
