from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import BoolArray, Int32Array

from ..type_alias import DescriptorArray
from .backends import KnnSearch
from .knn_match_array import SINGLE_NEIGHBOR
from .match_array import MatchArray

UNMATCHED = -1


@dataclass(frozen=True)
class CrossCheckFilter:
    """
    Keeps only the matches both descriptor blocks agree on.

    A match survives when the query descriptor's nearest gallery descriptor is also the
    gallery descriptor's nearest query descriptor. Establishing that needs the
    gallery-to-query direction as well, so this filter runs a second, one-neighbour
    search rather than re-reading the forward one: the gallery descriptor's true nearest
    query may be one that the forward pass never matched, or that the ratio test
    removed, and no amount of work on the forward matches alone can find it.

    This is the same filter as ``cv2.BFMatcher(..., crossCheck=True)``, and it expects
    the same input: matches in which each query descriptor appears at most once, paired
    with its nearest gallery descriptor. :class:`KeypointMatcher` produces exactly that.

    Attributes
    ----------
    search : KnnSearch
        Backend used for the gallery-to-query pass. Use the same backend and metric as
        the forward pass, or the two directions will not agree.
    """

    search: KnnSearch

    def filter(
        self,
        matches: MatchArray,
        query_descriptors: DescriptorArray,
        gallery_descriptors: DescriptorArray,
    ) -> MatchArray:
        """
        Drop the matches the gallery side does not agree with.

        Parameters
        ----------
        matches : MatchArray
            Forward matches, whose indices address the two descriptor blocks.
        query_descriptors : DescriptorArray
            Query descriptors with shape ``(M, D)``.
        gallery_descriptors : DescriptorArray
            Gallery descriptors with shape ``(N, D)``.

        Returns
        -------
        MatchArray
            Matches that are mutually nearest, in their original order.
        """
        if matches.is_empty:
            return matches
        return matches.select(self._is_agreed(matches, query_descriptors, gallery_descriptors))

    def _is_agreed(
        self,
        matches: MatchArray,
        query_descriptors: DescriptorArray,
        gallery_descriptors: DescriptorArray,
    ) -> BoolArray:
        """
        Mark the matches the gallery side agrees with.

        Parameters
        ----------
        matches : MatchArray
            Forward matches.
        query_descriptors : DescriptorArray
            Query descriptors with shape ``(M, D)``.
        gallery_descriptors : DescriptorArray
            Gallery descriptors with shape ``(N, D)``.

        Returns
        -------
        BoolArray
            Mask with shape ``(len(matches),)``.
        """
        reverse = self.search.search(
            gallery_descriptors,
            query_descriptors,
            SINGLE_NEIGHBOR,
        )
        nearest_query: Int32Array = np.full(
            int(gallery_descriptors.shape[0]),
            UNMATCHED,
            dtype=np.int32,
        )
        nearest_query[reverse.query_indices] = reverse.gallery_indices[:, 0]
        is_agreed: BoolArray = nearest_query[matches.gallery_indices] == matches.query_indices
        return is_agreed

    def __str__(self) -> str:
        """
        Compact single-line summary.

        Returns
        -------
        str
            Backend driving the gallery-to-query pass.
        """
        return f"CrossCheckFilter(search={type(self.search).__name__})"
