from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import BoolArray, Int32Array
from parameter_validator import ParameterValidator

from ..type_alias import DescriptorArray
from .cross_check_method import CrossCheckMethod
from .knn_match_array import MINIMUM_RATIO_TEST_NEIGHBORS, SINGLE_NEIGHBOR
from .match_array import MatchArray
from .search import KnnSearcher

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

    With :attr:`CrossCheckMethod.MUTUAL_NEAREST` this is the same filter as
    ``cv2.BFMatcher(..., crossCheck=True)``; with
    :attr:`CrossCheckMethod.MUTUAL_RATIO_TEST` and a ratio threshold, the
    gallery-to-query pass must also pass the ratio test. Either expects matches in which
    each query descriptor appears at most once, paired with its nearest gallery
    descriptor. :class:`KeypointMatcher` produces exactly that.

    Attributes
    ----------
    searcher : KnnSearcher
        Backend used for the gallery-to-query pass. Use the same backend and metric as
        the forward pass, or the two directions will not agree.
    method : CrossCheckMethod
        How the gallery-to-query pass agrees with a match.
    ratio_threshold : float | None
        Ratio threshold of the gallery-to-query pass under
        :attr:`CrossCheckMethod.MUTUAL_RATIO_TEST`, in ``(0, 1)``; ``None`` when the
        forward pass has no ratio test, which leaves the nearest neighbour.
    """

    searcher: KnnSearcher
    method: CrossCheckMethod = CrossCheckMethod.MUTUAL_NEAREST
    ratio_threshold: float | None = None

    def __post_init__(self) -> None:
        ParameterValidator.require_instances(CrossCheckMethod, method=self.method)
        if self.ratio_threshold is not None:
            ParameterValidator.require_open_unit_interval(ratio_threshold=self.ratio_threshold)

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
        nearest_query: Int32Array = np.full(
            int(gallery_descriptors.shape[0]),
            UNMATCHED,
            dtype=np.int32,
        )
        match self.method:
            case CrossCheckMethod.MUTUAL_RATIO_TEST if self.ratio_threshold is not None:
                distinctive = self.searcher.search(
                    gallery_descriptors,
                    query_descriptors,
                    MINIMUM_RATIO_TEST_NEIGHBORS,
                ).apply_ratio_test(self.ratio_threshold)
                nearest_query[distinctive.query_indices] = distinctive.gallery_indices
            case CrossCheckMethod.MUTUAL_NEAREST | CrossCheckMethod.MUTUAL_RATIO_TEST:
                reverse = self.searcher.search(
                    gallery_descriptors,
                    query_descriptors,
                    SINGLE_NEIGHBOR,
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
            Backend driving the gallery-to-query pass, the method and its ratio.
        """
        return (
            f"CrossCheckFilter(searcher={type(self.searcher).__name__}, "
            + f"method={self.method.name}, ratio_threshold={self.ratio_threshold})"
        )
