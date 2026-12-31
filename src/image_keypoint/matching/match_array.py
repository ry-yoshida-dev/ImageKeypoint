from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import BoolArray, Float32Array, IndexArray, Int32Array

from ..lowest_value_selector import LowestValueSelector
from ..read_only_array import ReadOnlyArray
from ..type_alias import Selector


@dataclass(frozen=True, eq=False)
class MatchArray:
    """
    A set of one-to-one descriptor matches held as parallel NumPy arrays.

    Row ``i`` states that query descriptor ``query_indices[i]`` was matched to gallery
    descriptor ``gallery_indices[i]`` at distance ``distances[i]``. Every filter and
    ordering operation is a vectorised array expression, and instances are immutable.

    The filters here see only the matches they are given, which is all some of them
    need. Cross-checking is not one of them: deciding whether a gallery descriptor
    prefers this query over every other one requires the descriptors themselves, so it
    lives in :class:`CrossCheckFilter` rather than here.

    Attributes
    ----------
    query_indices : Int32Array
        Row indices into the query descriptors, with shape ``(M,)``.
    gallery_indices : Int32Array
        Row indices into the gallery descriptors, with shape ``(M,)``.
    distances : Float32Array
        Descriptor distance of each match, with shape ``(M,)``.
    """

    query_indices: Int32Array
    gallery_indices: Int32Array
    distances: Float32Array

    def __post_init__(self) -> None:
        query_indices = np.ascontiguousarray(self.query_indices, dtype=np.int32).reshape(-1)
        gallery_indices = np.ascontiguousarray(self.gallery_indices, dtype=np.int32).reshape(-1)
        distances = np.ascontiguousarray(self.distances, dtype=np.float32).reshape(-1)
        if not query_indices.shape == gallery_indices.shape == distances.shape:
            raise ValueError(
                "query_indices, gallery_indices and distances must have the same "
                f"length, got {query_indices.shape[0]}, {gallery_indices.shape[0]} "
                f"and {distances.shape[0]}"
            )
        object.__setattr__(self, "query_indices", ReadOnlyArray.view(query_indices))
        object.__setattr__(self, "gallery_indices", ReadOnlyArray.view(gallery_indices))
        object.__setattr__(self, "distances", ReadOnlyArray.view(distances))

    @classmethod
    def empty(cls) -> MatchArray:
        """
        Build a set holding no matches.

        Returns
        -------
        MatchArray
            Array of length zero with correctly typed columns.
        """
        return cls(
            query_indices=np.empty(0, dtype=np.int32),
            gallery_indices=np.empty(0, dtype=np.int32),
            distances=np.empty(0, dtype=np.float32),
        )

    @property
    def count(self) -> int:
        """
        Return the number of matches.

        Returns
        -------
        int
            Length of every column.
        """
        return int(self.query_indices.shape[0])

    @property
    def is_empty(self) -> bool:
        """
        Whether the set holds no matches.

        Returns
        -------
        bool
            ``True`` when :attr:`count` is zero.
        """
        return self.count == 0

    @property
    def mean_distance(self) -> float:
        """
        Average descriptor distance.

        Returns
        -------
        float
            Mean of ``distances``, or ``nan`` when there are no matches.
        """
        if self.is_empty:
            return float("nan")
        return float(np.mean(self.distances))

    def __len__(self) -> int:
        """
        Return the number of matches.

        Returns
        -------
        int
            Same value as :attr:`count`.
        """
        return self.count

    def select(self, selector: Selector) -> MatchArray:
        """
        Take a subset of the matches.

        Parameters
        ----------
        selector : Selector
            Integer indices in any order, or a boolean mask of length ``M``.

        Returns
        -------
        MatchArray
            Array holding the selected matches, in the order given by ``selector``.
        """
        return MatchArray(
            query_indices=self.query_indices[selector],
            gallery_indices=self.gallery_indices[selector],
            distances=self.distances[selector],
        )

    def sorted_by_distance(self) -> MatchArray:
        """
        Order the matches from closest to furthest.

        Returns
        -------
        MatchArray
            Array ordered by ascending ``distances``.
        """
        return self.select(np.argsort(self.distances, kind="stable"))

    def top_by_distance(self, count: int) -> MatchArray:
        """
        Keep the closest matches.

        Parameters
        ----------
        count : int
            Number of matches to keep.

        Returns
        -------
        MatchArray
            Array of at most ``count`` matches, ordered by ascending ``distances``.

        Raises
        ------
        ValueError
            If ``count`` is negative.
        """
        if count < 0:
            raise ValueError(f"count must not be negative, got {count}")
        if count >= self.count:
            return self.sorted_by_distance()
        return self.select(self.nearest_indices(count))

    def nearest_indices(self, count: int) -> IndexArray:
        """
        Rows of the closest matches.

        Only the requested rows are ordered, so the cost is linear in ``M`` plus a sort
        of ``count`` entries rather than a full sort.

        Parameters
        ----------
        count : int
            Number of rows to return. The result is shorter when fewer rows exist.

        Returns
        -------
        IndexArray
            At most ``count`` row indices, ordered by ascending distance with ties
            broken towards the lower row index.

        Raises
        ------
        ValueError
            If ``count`` is negative.
        """
        if count < 0:
            raise ValueError(f"count must not be negative, got {count}")
        return LowestValueSelector.lowest(self.distances, min(count, self.count))

    def filtered_by_distance(self, max_distance: float) -> MatchArray:
        """
        Drop matches whose descriptors are too far apart.

        Parameters
        ----------
        max_distance : float
            Largest distance to keep, inclusive.

        Returns
        -------
        MatchArray
            Array holding the matches at or below ``max_distance``.
        """
        return self.select(self.distances <= np.float32(max_distance))

    def unique_by_query(self) -> MatchArray:
        """
        Keep at most one match per query descriptor.

        Parameters are none; the closest match wins each group.

        Returns
        -------
        MatchArray
            Array in which every value of ``query_indices`` appears once.
        """
        return self.select(self._is_group_minimum(self.query_indices))

    def unique_by_gallery(self) -> MatchArray:
        """
        Keep at most one match per gallery descriptor.

        Returns
        -------
        MatchArray
            Array in which every value of ``gallery_indices`` appears once.
        """
        return self.select(self._is_group_minimum(self.gallery_indices))

    def __str__(self) -> str:
        """
        Compact single-line summary.

        Returns
        -------
        str
            Match count and mean distance.
        """
        if self.is_empty:
            return "MatchArray(count=0)"
        return f"MatchArray(count={self.count}, mean_distance={self.mean_distance:.3f})"

    def _is_group_minimum(self, group_keys: Int32Array) -> BoolArray:
        """
        Mark the closest match within each group of equal keys.

        Parameters
        ----------
        group_keys : Int32Array
            Grouping key per match, with shape ``(M,)``.

        Returns
        -------
        BoolArray
            Mask with shape ``(M,)``, ``True`` at the closest match of each group.
        """
        is_minimum = np.zeros(self.count, dtype=np.bool_)
        if self.is_empty:
            return is_minimum
        order: IndexArray = np.lexsort((self.distances, group_keys))
        sorted_keys = group_keys[order]
        is_group_start = np.empty(order.shape[0], dtype=np.bool_)
        is_group_start[0] = True
        np.not_equal(sorted_keys[1:], sorted_keys[:-1], out=is_group_start[1:])
        is_minimum[order[is_group_start]] = True
        return is_minimum
