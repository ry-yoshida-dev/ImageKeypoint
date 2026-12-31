from __future__ import annotations

from typing import Protocol

from ..detection import DetectionResult
from .matched_detections import MatchedDetections


class DetectionMatcher(Protocol):
    """
    Anything that matches two detection results.

    `KeypointMatcher` compares descriptors one by one and the learned matchers look at both
    images as a whole; code written against this protocol takes either.
    """

    def match(self, query: DetectionResult, gallery: DetectionResult) -> MatchedDetections:
        """
        Match two detection results.

        Parameters
        ----------
        query : DetectionResult
            Detections in the query image.
        gallery : DetectionResult
            Detections in the gallery image.

        Returns
        -------
        MatchedDetections
            Both detection results and the matches between them, the best first.
        """
        ...
