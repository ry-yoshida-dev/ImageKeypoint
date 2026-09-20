from __future__ import annotations

from dataclasses import dataclass

import cv2

from ...descriptor import DistanceMetric
from ...type_alias import DescriptorArray
from ..knn_match_array import KnnMatchArray
from .descriptor_converter import DescriptorConverter
from .match_converter import Cv2MatchConverter

KDTREE_ALGORITHM = 1
LSH_ALGORITHM = 6

type FlannSettings = dict[str, bool | int | float | str]


@dataclass(frozen=True)
class FlannKnnSearch:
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
    trees : int
        Number of randomised k-d trees. Used for real-valued descriptors.
    checks : int
        Number of leaves visited per query. Higher values trade speed for recall.
    table_count : int
        Number of hash tables. Used for binary descriptors.
    key_size : int
        Hash key length in bits. Used for binary descriptors.
    multi_probe_level : int
        Number of neighbouring hash buckets probed. Used for binary descriptors.
    """

    metric: DistanceMetric
    trees: int = 5
    checks: int = 50
    table_count: int = 6
    key_size: int = 12
    multi_probe_level: int = 1

    def __post_init__(self) -> None:
        if self.trees < 1:
            raise ValueError(f"trees must be at least 1, got {self.trees}")
        if self.checks < 1:
            raise ValueError(f"checks must be at least 1, got {self.checks}")
        if self.table_count < 1:
            raise ValueError(f"table_count must be at least 1, got {self.table_count}")
        if self.key_size < 1:
            raise ValueError(f"key_size must be at least 1, got {self.key_size}")
        if self.multi_probe_level < 0:
            raise ValueError(
                f"multi_probe_level must not be negative, got {self.multi_probe_level}"
            )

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

        search_settings: FlannSettings = {"checks": self.checks}
        matcher = cv2.FlannBasedMatcher(self._index_parameters(), search_settings)
        neighbor_groups = matcher.knnMatch(
            DescriptorConverter.to_metric_dtype(query_descriptors, self.metric),
            DescriptorConverter.to_metric_dtype(gallery_descriptors, self.metric),
            k=neighbor_count,
        )
        return Cv2MatchConverter.to_knn_match_array(neighbor_groups, neighbor_count)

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
                    "trees": self.trees,
                }
            case DistanceMetric.HAMMING:
                index_settings = {
                    "algorithm": LSH_ALGORITHM,
                    "table_number": self.table_count,
                    "key_size": self.key_size,
                    "multi_probe_level": self.multi_probe_level,
                }
        return index_settings
