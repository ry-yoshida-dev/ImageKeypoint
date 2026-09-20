from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ...descriptor import DistanceMetric
from ...type_alias import DescriptorArray, Float32Array, IndexArray
from ..knn_match_array import KnnMatchArray
from .distance_calculator import DistanceCalculator

DEFAULT_BLOCK_SIZE = 2048


@dataclass(frozen=True)
class NumpyKnnSearch:
    """
    Exact nearest-descriptor search computed entirely in NumPy.

    The query block is processed in slices so that only ``block_size`` rows of the
    distance matrix exist at a time, which bounds peak memory independently of how many
    query descriptors are matched. Within a slice the neighbours are found with
    ``np.argpartition`` followed by a sort of the ``k`` survivors, so no Python-level
    loop touches individual descriptors.

    :class:`BruteForceKnnSearch` is faster for the same exact result and is the default.
    Reach for this backend when peak memory has to be bounded by an explicit block size,
    when ties must break deterministically towards the lower gallery index, or when the
    distance matrix is wanted directly through :class:`DistanceCalculator`.

    Attributes
    ----------
    metric : DistanceMetric
        Distance function used to compare descriptors.
    block_size : int
        Number of query descriptors handled per slice.
    """

    metric: DistanceMetric
    block_size: int = DEFAULT_BLOCK_SIZE

    def __post_init__(self) -> None:
        if self.block_size < 1:
            raise ValueError(f"block_size must be at least 1, got {self.block_size}")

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
            Neighbours ordered from closest to furthest along each row. The result is
            empty when either block is empty or when the gallery holds fewer than
            ``neighbor_count`` descriptors.

        Raises
        ------
        ValueError
            If ``neighbor_count`` is not positive, or if the descriptor blocks cannot be
            compared.
        """
        if neighbor_count < 1:
            raise ValueError(f"neighbor_count must be at least 1, got {neighbor_count}")
        query_count = int(query_descriptors.shape[0])
        gallery_count = int(gallery_descriptors.shape[0])
        if query_count == 0 or gallery_count < neighbor_count:
            return KnnMatchArray.empty(neighbor_count=neighbor_count)

        calculator = DistanceCalculator(metric=self.metric)
        gallery_indices = np.empty((query_count, neighbor_count), dtype=np.int32)
        distances = np.empty((query_count, neighbor_count), dtype=np.float32)
        for start in range(0, query_count, self.block_size):
            stop = min(start + self.block_size, query_count)
            block = calculator.compute(
                query_descriptors[start:stop],
                gallery_descriptors,
            )
            block_indices, block_distances = self._take_nearest(block, neighbor_count)
            gallery_indices[start:stop] = block_indices
            distances[start:stop] = block_distances
        return KnnMatchArray(
            query_indices=np.arange(query_count, dtype=np.int32),
            gallery_indices=gallery_indices,
            distances=distances,
        )

    @staticmethod
    def _take_nearest(
        distance_block: Float32Array,
        neighbor_count: int,
    ) -> tuple[IndexArray, Float32Array]:
        """
        Extract the nearest neighbours of every row of a distance block.

        Parameters
        ----------
        distance_block : Float32Array
            Distances with shape ``(B, N)`` for one slice of query descriptors.
        neighbor_count : int
            Number of neighbours to keep per row, at most ``N``.

        Returns
        -------
        tuple[IndexArray, Float32Array]
            Column indices and distances, each with shape ``(B, neighbor_count)`` and
            ordered from closest to furthest along each row.
        """
        candidates: IndexArray = np.argpartition(
            distance_block,
            neighbor_count - 1,
            axis=1,
        )[:, :neighbor_count]
        candidate_distances = np.take_along_axis(distance_block, candidates, axis=1)
        order = np.argsort(candidate_distances, axis=1, kind="stable")
        return (
            np.take_along_axis(candidates, order, axis=1),
            np.take_along_axis(candidate_distances, order, axis=1),
        )
