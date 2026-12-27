from __future__ import annotations

from dataclasses import dataclass

import cv2

from .....descriptor import DistanceMetric
from .....type_alias import DescriptorArray
from ....knn_match_array import KnnMatchArray
from ...descriptor_converter import DescriptorConverter
from ...match_converter import MatchConverter


@dataclass(frozen=True)
class BruteForceKnnSearcher:
    """
    Exact nearest-descriptor search driven by ``cv2.BFMatcher``.

    This is the default backend. OpenCV's brute-force kernel is vectorised and threaded,
    and measures roughly twice as fast as the equivalent NumPy matrix product even after
    its match objects are converted to arrays, so the conversion is done once here and
    the rest of the pipeline stays array-only.

    Use :class:`NumpyKnnSearcher` instead when the distance matrix itself is wanted, when
    peak memory must be bounded by an explicit block size, or when tie-breaking has to
    be deterministic.

    Attributes
    ----------
    metric : DistanceMetric
        Distance function used to compare descriptors.
    """

    metric: DistanceMetric

    def search(
        self,
        query_descriptors: DescriptorArray,
        gallery_descriptors: DescriptorArray,
        neighbor_count: int,
    ) -> KnnMatchArray:
        """
        Find the nearest gallery descriptors for each query descriptor.

        Parameters
        ----------
        query_descriptors : DescriptorArray
            Query descriptors with shape ``(M, D)``.
        gallery_descriptors : DescriptorArray
            Gallery descriptors with shape ``(N, D)``.
        neighbor_count : int
            Number of neighbours to return per query descriptor.

        Returns
        -------
        KnnMatchArray
            Neighbours ordered from closest to furthest along each row, omitting queries
            with fewer than ``neighbor_count`` neighbours.

        Raises
        ------
        ValueError
            If ``neighbor_count`` is not positive.
        """
        if neighbor_count < 1:
            raise ValueError(f"neighbor_count must be at least 1, got {neighbor_count}")
        if query_descriptors.shape[0] == 0 or gallery_descriptors.shape[0] == 0:
            return KnnMatchArray.empty(neighbor_count=neighbor_count)

        matcher = cv2.BFMatcher(self.metric.cv2_norm)
        neighbor_groups = matcher.knnMatch(
            DescriptorConverter.to_metric_dtype(query_descriptors, self.metric),
            DescriptorConverter.to_metric_dtype(gallery_descriptors, self.metric),
            k=neighbor_count,
        )
        return MatchConverter.to_knn_match_array(neighbor_groups, neighbor_count)
