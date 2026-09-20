from __future__ import annotations

from dataclasses import dataclass, field

from ..descriptor import DescriptorKind
from ..detection import DetectionResult
from ..type_alias import DescriptorArray
from .backends import KnnSearch
from .knn_match_array import KnnMatchArray
from .match_array import MatchArray
from .matched_pair import MatchedPair
from .parameter import MatchingParameters


@dataclass(repr=False, eq=False)
class KeypointMatcher:
    """
    Descriptor matching from raw descriptors through to a verified match set.

    The pipeline is fixed and every stage is an array operation: retrieve the ``k``
    nearest neighbours, reduce them to one match per query with either the ratio test or
    the nearest neighbour, optionally keep only mutually closest matches, optionally
    drop matches beyond a distance bound, and order the survivors by distance.

    Attributes
    ----------
    parameters : MatchingParameters
        Configuration of the pipeline.
    search : KnnSearch
        Nearest-neighbour backend built during initialisation.
    """

    parameters: MatchingParameters
    search: KnnSearch = field(init=False)

    def __post_init__(self) -> None:
        self.search = self.parameters.build_search()

    def search_neighbors(
        self,
        query_descriptors: DescriptorArray,
        gallery_descriptors: DescriptorArray,
    ) -> KnnMatchArray:
        """
        Retrieve the nearest gallery descriptors without reducing them.

        Use this when the neighbour distances themselves are wanted, for example to
        choose a ratio threshold from their distribution.

        Parameters
        ----------
        query_descriptors : DescriptorArray
            Query descriptors with shape ``(M, D)``.
        gallery_descriptors : DescriptorArray
            Gallery descriptors with shape ``(N, D)``.

        Returns
        -------
        KnnMatchArray
            ``parameters.neighbor_count`` neighbours per query descriptor.
        """
        return self.search.search(
            query_descriptors,
            gallery_descriptors,
            self.parameters.neighbor_count,
        )

    def match_descriptors(
        self,
        query_descriptors: DescriptorArray,
        gallery_descriptors: DescriptorArray,
    ) -> MatchArray:
        """
        Match two descriptor blocks and apply the configured filters.

        Parameters
        ----------
        query_descriptors : DescriptorArray
            Query descriptors with shape ``(M, D)``.
        gallery_descriptors : DescriptorArray
            Gallery descriptors with shape ``(N, D)``.

        Returns
        -------
        MatchArray
            Surviving matches, ordered by ascending descriptor distance.
        """
        neighbors = self.search_neighbors(query_descriptors, gallery_descriptors)
        if self.parameters.is_ratio_test_enabled:
            matches = neighbors.apply_ratio_test(self.parameters.ratio_threshold)
        else:
            matches = neighbors.best()
        if self.parameters.is_mutual_best_enabled:
            matches = matches.mutual_best()
        if self.parameters.max_distance is not None:
            matches = matches.filtered_by_distance(self.parameters.max_distance)
        return matches.sorted_by_distance()

    def match(
        self,
        query: DetectionResult,
        gallery: DetectionResult,
    ) -> MatchedPair:
        """
        Match two detection results.

        Parameters
        ----------
        query : DetectionResult
            Detections in the query image. Must carry descriptors of the configured
            kind.
        gallery : DetectionResult
            Detections in the gallery image. Must carry descriptors of the configured
            kind.

        Returns
        -------
        MatchedPair
            Both detection results and the matches between them, ordered by ascending
            descriptor distance.

        Raises
        ------
        ValueError
            If either result carries no descriptors, if their descriptor kinds disagree
            with ``parameters.descriptor_kind``, or if their descriptor widths differ.
        """
        self._validate_side(query, "query")
        self._validate_side(gallery, "gallery")
        if query.descriptor_dimension != gallery.descriptor_dimension:
            raise ValueError(
                "query and gallery descriptors must have the same width, got "
                f"{query.descriptor_dimension} and {gallery.descriptor_dimension}"
            )
        if query.descriptors is None or gallery.descriptors is None:
            return MatchedPair(query=query, gallery=gallery, matches=MatchArray.empty())
        return MatchedPair(
            query=query,
            gallery=gallery,
            matches=self.match_descriptors(query.descriptors, gallery.descriptors),
        )

    def _validate_side(self, result: DetectionResult, side: str) -> None:
        """
        Check that one side of a pair can be matched with this configuration.

        An empty detection result is accepted, since a method that found nothing is a
        normal outcome rather than a misconfiguration.

        Parameters
        ----------
        result : DetectionResult
            Detection result to check.
        side : str
            ``"query"`` or ``"gallery"``, used in the error message.

        Raises
        ------
        ValueError
            If the result carries no descriptors while holding keypoints, or if its
            descriptor kind disagrees with the configured one.
        """
        kind = result.descriptor_kind
        if kind is DescriptorKind.NONE:
            if result.is_empty:
                return
            raise ValueError(
                f"the {side} detection result carries no descriptors; "
                f"{result.method.value} produces keypoints only"
            )
        if kind is not self.parameters.descriptor_kind:
            raise ValueError(
                f"the {side} detection result holds {kind.value} descriptors but this "
                f"matcher is configured for {self.parameters.descriptor_kind.value}"
            )

    def __str__(self) -> str:
        """
        Compact single-line summary.

        Returns
        -------
        str
            Backend, metric and which filters are enabled.
        """
        filters = [
            name
            for name, is_enabled in (
                ("ratio_test", self.parameters.is_ratio_test_enabled),
                ("mutual_best", self.parameters.is_mutual_best_enabled),
                ("max_distance", self.parameters.max_distance is not None),
            )
            if is_enabled
        ]
        return (
            f"KeypointMatcher(backend={self.parameters.backend.value}, "
            f"metric={self.parameters.distance_metric.value}, "
            f"filters={'+'.join(filters) if filters else 'none'})"
        )
