from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import Float32Array, Int32Array

from ..read_only_array import ReadOnlyArray
from ..type_alias import Selector
from .match_array import MatchArray

MINIMUM_RATIO_TEST_NEIGHBORS = 2
SINGLE_NEIGHBOR = 1


@dataclass(frozen=True, eq=False)
class KnnMatchArray:
    """
    The ``k`` nearest gallery descriptors for each query descriptor.

    Row ``i`` holds the ``k`` neighbours of query descriptor ``query_indices[i]``,
    ordered from closest to furthest, so column ``0`` is the nearest neighbour and
    column ``1`` the second nearest. Every row is complete: a backend that cannot
    return ``k`` neighbours for a query drops that row rather than padding it.

    This is the shape Lowe's ratio test wants. With the neighbours in columns the test
    is one comparison over two array columns, instead of a loop over nested match lists.

    Attributes
    ----------
    query_indices : Int32Array
        Row indices into the query descriptors, with shape ``(M,)``.
    gallery_indices : Int32Array
        Row indices into the gallery descriptors, with shape ``(M, k)``.
    distances : Float32Array
        Descriptor distances, with shape ``(M, k)``, ascending along each row.
    """

    query_indices: Int32Array
    gallery_indices: Int32Array
    distances: Float32Array

    def __post_init__(self) -> None:
        query_indices = np.ascontiguousarray(self.query_indices, dtype=np.int32).reshape(-1)
        gallery_indices = np.ascontiguousarray(self.gallery_indices, dtype=np.int32)
        distances = np.ascontiguousarray(self.distances, dtype=np.float32)
        if gallery_indices.ndim != 2:
            raise ValueError(f"gallery_indices must have shape (M, k), got {gallery_indices.shape}")
        if gallery_indices.shape != distances.shape:
            raise ValueError(
                "gallery_indices and distances must have the same shape, got "
                f"{gallery_indices.shape} and {distances.shape}"
            )
        if query_indices.shape[0] != gallery_indices.shape[0]:
            raise ValueError(
                "query_indices must have one entry per row of gallery_indices, got "
                f"{query_indices.shape[0]} and {gallery_indices.shape[0]}"
            )
        object.__setattr__(self, "query_indices", ReadOnlyArray.view(query_indices))
        object.__setattr__(self, "gallery_indices", ReadOnlyArray.view(gallery_indices))
        object.__setattr__(self, "distances", ReadOnlyArray.view(distances))

    @classmethod
    def empty(cls, neighbor_count: int) -> KnnMatchArray:
        """
        Build a set holding no matches.

        Parameters
        ----------
        neighbor_count : int
            Number of neighbour columns the empty result should declare.

        Returns
        -------
        KnnMatchArray
            Array with zero rows and ``neighbor_count`` columns.

        Raises
        ------
        ValueError
            If ``neighbor_count`` is not positive.
        """
        if neighbor_count < 1:
            raise ValueError(f"neighbor_count must be at least 1, got {neighbor_count}")
        return cls(
            query_indices=np.empty(0, dtype=np.int32),
            gallery_indices=np.empty((0, neighbor_count), dtype=np.int32),
            distances=np.empty((0, neighbor_count), dtype=np.float32),
        )

    @property
    def count(self) -> int:
        """
        Return the number of query descriptors with neighbours.

        Returns
        -------
        int
            Row count.
        """
        return int(self.query_indices.shape[0])

    @property
    def neighbor_count(self) -> int:
        """
        Return the number of neighbours stored per query descriptor.

        Returns
        -------
        int
            Column count of ``gallery_indices``.
        """
        return int(self.gallery_indices.shape[1])

    @property
    def is_empty(self) -> bool:
        """
        Whether the set holds no rows.

        Returns
        -------
        bool
            ``True`` when :attr:`count` is zero.
        """
        return self.count == 0

    def __len__(self) -> int:
        """
        Return the number of query descriptors with neighbours.

        Returns
        -------
        int
            Same value as :attr:`count`.
        """
        return self.count

    def select(self, selector: Selector) -> KnnMatchArray:
        """
        Take a subset of the rows.

        Parameters
        ----------
        selector : Selector
            Integer indices in any order, or a boolean mask of length ``M``.

        Returns
        -------
        KnnMatchArray
            Array holding the selected rows.
        """
        return KnnMatchArray(
            query_indices=self.query_indices[selector],
            gallery_indices=self.gallery_indices[selector],
            distances=self.distances[selector],
        )

    def best(self) -> MatchArray:
        """
        Reduce each row to its nearest neighbour.

        Returns
        -------
        MatchArray
            One match per row, taken from column ``0``.
        """
        return MatchArray(
            query_indices=self.query_indices,
            gallery_indices=self.gallery_indices[:, 0],
            distances=self.distances[:, 0],
        )

    def apply_ratio_test(self, threshold: float = 0.75) -> MatchArray:
        """
        Keep the matches whose nearest neighbour is distinctly closer than the second.

        This is Lowe's ratio test, written as ``nearest < threshold * second`` so that
        no division is needed and a second neighbour at distance zero rejects the row
        rather than producing an undefined ratio.

        Parameters
        ----------
        threshold : float
            Ratio a match must beat, in ``(0, 1)``. Lower values keep fewer but more
            distinctive matches.

        Returns
        -------
        MatchArray
            One match per surviving row, taken from column ``0``.

        Raises
        ------
        ValueError
            If ``threshold`` does not lie strictly between 0 and 1, or if fewer than two
            neighbours are stored.
        """
        if not 0.0 < threshold < 1.0:
            raise ValueError(f"threshold must lie strictly between 0 and 1, got {threshold}")
        if self.neighbor_count < MINIMUM_RATIO_TEST_NEIGHBORS:
            raise ValueError(
                "the ratio test compares the two nearest neighbours, so it needs "
                f"neighbor_count >= {MINIMUM_RATIO_TEST_NEIGHBORS}, got "
                f"{self.neighbor_count}"
            )
        nearest = self.distances[:, 0]
        second_nearest = self.distances[:, 1]
        is_distinctive = nearest < np.float32(threshold) * second_nearest
        return MatchArray(
            query_indices=self.query_indices[is_distinctive],
            gallery_indices=self.gallery_indices[is_distinctive, 0],
            distances=nearest[is_distinctive],
        )

    def __str__(self) -> str:
        """
        Compact single-line summary.

        Returns
        -------
        str
            Row count and neighbour count.
        """
        return f"KnnMatchArray(count={self.count}, neighbor_count={self.neighbor_count})"
