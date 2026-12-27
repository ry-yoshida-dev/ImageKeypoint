from __future__ import annotations

from typing import Protocol

from ...type_alias import DescriptorArray
from ..knn_match_array import KnnMatchArray


class KnnSearcher(Protocol):
    """
    Anything that finds the nearest gallery descriptors of query descriptors.

    Results are reported as index and distance arrays.
    """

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
            Neighbours ordered from closest to furthest along each row. Rows for which
            fewer than ``neighbor_count`` neighbours exist are omitted.
        """
        ...
