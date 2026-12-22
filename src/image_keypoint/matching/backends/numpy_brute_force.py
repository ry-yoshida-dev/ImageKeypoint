from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import Float32Array, IndexArray

from ...descriptor import DistanceMetric
from ...type_alias import DescriptorArray
from ..knn_match_array import KnnMatchArray
from .distance_calculator import DistanceCalculator
from .neighbor_block import NeighborBlock

DEFAULT_BLOCK_SIZE = 2048


@dataclass(frozen=True)
class NumpyKnnSearch:
    """
    Exact nearest-descriptor search computed entirely in NumPy.

    The query block is processed in slices so that only ``block_size`` rows of the
    distance matrix exist at a time, which bounds peak memory independently of how many
    query descriptors are matched. The gallery is projected once, before the loop, so
    that the eightfold expansion a Hamming search needs is paid once rather than once
    per slice.

    Within a slice the neighbours are taken by repeated ``np.argmin``, each pass
    retiring the row's current best. That needs no index array beside the distance
    block, and no slice outlives the call that consumes it, so peak memory really is
    one block. Ties settle towards the lower gallery index, because ``np.argmin``
    reports the first minimum.

    :class:`BruteForceKnnSearch` is faster for the same exact result and is the default.
    Reach for this backend when peak memory has to be bounded by an explicit block size,
    when ties must break deterministically, or when the distance matrix is wanted
    directly through :class:`DistanceCalculator`.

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
        gallery = calculator.project(gallery_descriptors)
        gallery_indices = np.empty((query_count, neighbor_count), dtype=np.int32)
        distances = np.empty((query_count, neighbor_count), dtype=np.float32)
        for start in range(0, query_count, self.block_size):
            stop = min(start + self.block_size, query_count)
            block = self._take_nearest(
                calculator.compute_against(query_descriptors[start:stop], gallery),
                neighbor_count,
            )
            gallery_indices[start:stop] = block.gallery_indices
            distances[start:stop] = block.distances
        return KnnMatchArray(
            query_indices=np.arange(query_count, dtype=np.int32),
            gallery_indices=gallery_indices,
            distances=distances,
        )

    @staticmethod
    def _take_nearest(
        distance_block: Float32Array,
        neighbor_count: int,
    ) -> NeighborBlock:
        """
        Extract the nearest neighbours of every row of a distance block.

        The block is consumed: each pass writes infinity over the entries it has taken,
        so that the next pass finds the next nearest. Callers pass a block they own.

        Parameters
        ----------
        distance_block : Float32Array
            Distances with shape ``(B, N)`` for one slice of query descriptors.
        neighbor_count : int
            Number of neighbours to keep per row, at most ``N``.

        Returns
        -------
        NeighborBlock
            Column indices and distances, each with shape ``(B, neighbor_count)`` and
            ordered from closest to furthest along each row.
        """
        row_count = int(distance_block.shape[0])
        rows: IndexArray = np.arange(row_count)
        indices: IndexArray = np.empty((row_count, neighbor_count), dtype=np.intp)
        distances: Float32Array = np.empty((row_count, neighbor_count), dtype=np.float32)
        for column in range(neighbor_count):
            nearest = np.argmin(distance_block, axis=1)
            indices[:, column] = nearest
            distances[:, column] = distance_block[rows, nearest]
            distance_block[rows, nearest] = np.float32(np.inf)
        return NeighborBlock(gallery_indices=indices, distances=distances)
