from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np

from ..knn_match_array import KnnMatchArray


class Cv2MatchConverter:
    """
    One-shot conversion of OpenCV match objects into columns.

    ``cv2.BFMatcher`` and ``cv2.FlannBasedMatcher`` both report neighbours as a nested
    sequence of ``cv2.DMatch`` objects. Reading them costs one Python attribute access
    per neighbour, so it is done once here and never again downstream.

    A query for which the matcher returned fewer than the requested number of
    neighbours is dropped, which keeps every :class:`KnnMatchArray` row complete and
    lets the ratio test rely on column ``1`` existing.

    This class is internal: ``cv2.DMatch`` never reaches the public API.
    """

    @staticmethod
    def to_knn_match_array(
        neighbor_groups: Sequence[Sequence[cv2.DMatch]],
        neighbor_count: int,
    ) -> KnnMatchArray:
        """
        Convert nested OpenCV matches into a :class:`KnnMatchArray`.

        Parameters
        ----------
        neighbor_groups : Sequence[Sequence[cv2.DMatch]]
            One group of matches per query descriptor, in query order, each group
            ordered from closest to furthest.
        neighbor_count : int
            Number of neighbours a group must hold to be kept.

        Returns
        -------
        KnnMatchArray
            Complete rows only, with the neighbours held in columns.
        """
        complete = [group for group in neighbor_groups if len(group) >= neighbor_count]
        if len(complete) == 0:
            return KnnMatchArray.empty(neighbor_count=neighbor_count)
        query_indices = np.fromiter(
            (group[0].queryIdx for group in complete),
            dtype=np.int32,
            count=len(complete),
        )
        neighbor_total = len(complete) * neighbor_count
        gallery_indices = np.fromiter(
            (match.trainIdx for group in complete for match in group[:neighbor_count]),
            dtype=np.int32,
            count=neighbor_total,
        ).reshape(-1, neighbor_count)
        distances = np.fromiter(
            (match.distance for group in complete for match in group[:neighbor_count]),
            dtype=np.float32,
            count=neighbor_total,
        ).reshape(-1, neighbor_count)
        return KnnMatchArray(
            query_indices=query_indices,
            gallery_indices=gallery_indices,
            distances=distances,
        )
