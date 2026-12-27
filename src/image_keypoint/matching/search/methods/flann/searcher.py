from __future__ import annotations

from dataclasses import dataclass, field

import cv2

from .....descriptor import DistanceMetric
from .....type_alias import DescriptorArray
from ....knn_match_array import KnnMatchArray
from ...descriptor_converter import DescriptorConverter
from ...match_converter import MatchConverter
from .parameter import FlannSearchParameters

KDTREE_ALGORITHM = 1
LSH_ALGORITHM = 6

type FlannSettings = dict[str, bool | int | float | str]


@dataclass(frozen=True)
class FlannKnnSearcher:
    """
    Approximate nearest-descriptor search through ``cv2.FlannBasedMatcher``.

    The index type follows the metric: randomised k-d trees for real-valued descriptors
    and locality-sensitive hashing for binary ones. OpenCV returns nested match objects,
    which are converted to index and distance arrays here so that the rest of the
    pipeline never sees them. A query for which FLANN returns fewer than
    ``neighbor_count`` neighbours is dropped, keeping :class:`KnnMatchArray` rows
    complete.

    Attributes
    ----------
    metric : DistanceMetric
        Distance function used to compare descriptors, which selects the index type.
    parameters : FlannSearchParameters
        Index and search settings.
    """

    metric: DistanceMetric
    parameters: FlannSearchParameters = field(default_factory=lambda: FlannSearchParameters())

    def search(
        self,
        query_descriptors: DescriptorArray,
        gallery_descriptors: DescriptorArray,
        neighbor_count: int,
    ) -> KnnMatchArray:
        """
        Find approximate nearest gallery descriptors for each query descriptor.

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
            for which fewer than ``neighbor_count`` neighbours were found.

        Raises
        ------
        ValueError
            If ``neighbor_count`` is not positive.
        """
        if neighbor_count < 1:
            raise ValueError(f"neighbor_count must be at least 1, got {neighbor_count}")
        if query_descriptors.shape[0] == 0 or gallery_descriptors.shape[0] == 0:
            return KnnMatchArray.empty(neighbor_count=neighbor_count)

        search_settings: FlannSettings = {"checks": self.parameters.checks}
        matcher = cv2.FlannBasedMatcher(self._index_parameters(), search_settings)
        neighbor_groups = matcher.knnMatch(
            DescriptorConverter.to_metric_dtype(query_descriptors, self.metric),
            DescriptorConverter.to_metric_dtype(gallery_descriptors, self.metric),
            k=neighbor_count,
        )
        return MatchConverter.to_knn_match_array(neighbor_groups, neighbor_count)

    def _index_parameters(self) -> FlannSettings:
        """
        Build the FLANN index description for this metric.

        Returns
        -------
        FlannSettings
            Index parameters accepted by ``cv2.FlannBasedMatcher``.
        """
        index_settings: FlannSettings
        match self.metric:
            case DistanceMetric.L2:
                index_settings = {
                    "algorithm": KDTREE_ALGORITHM,
                    "trees": self.parameters.trees,
                }
            case DistanceMetric.HAMMING:
                index_settings = {
                    "algorithm": LSH_ALGORITHM,
                    "table_number": self.parameters.table_count,
                    "key_size": self.parameters.key_size,
                    "multi_probe_level": self.parameters.multi_probe_level,
                }
        return index_settings
