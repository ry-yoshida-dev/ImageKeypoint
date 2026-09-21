from __future__ import annotations

from dataclasses import dataclass

from ...type_alias import Float32Array, IndexArray


@dataclass(frozen=True, eq=False)
class NeighborBlock:
    """
    The nearest neighbours of one slice of query descriptors.

    A blocked search assembles its result from slices, and each slice contributes the
    same two columns for the same rows. Carrying them together keeps the pair that has
    to stay aligned from being passed around as two loose arrays.

    Attributes
    ----------
    gallery_indices : IndexArray
        Gallery rows with shape ``(B, k)``, ordered from closest to furthest along each
        row.
    distances : Float32Array
        Distances with shape ``(B, k)``, aligned with ``gallery_indices``.
    """

    gallery_indices: IndexArray
    distances: Float32Array
