from __future__ import annotations

from dataclasses import dataclass

from ...type_alias import Float32Array


@dataclass(frozen=True, eq=False)
class GalleryProjection:
    """
    A gallery descriptor block prepared once for repeated distance computation.

    Both supported metrics reduce to the same identity,
    ``d(a, b) = a.a + b.b - 2 a.b``, once the descriptors are in the right form: real
    vectors for Euclidean distance, one column per bit for Hamming distance. The
    right-hand block and its self products depend only on the gallery, so a search that
    walks the query descriptors in slices computes them here once rather than once per
    slice.

    Attributes
    ----------
    matrix : Float32Array
        Projected gallery with shape ``(N, W)``, where ``W`` is the descriptor width for
        Euclidean distance and eight times that for Hamming distance.
    self_products : Float32Array
        Each row's dot product with itself, with shape ``(N,)``. This is the squared
        norm for Euclidean distance and the set-bit count for Hamming distance.
    """

    matrix: Float32Array
    self_products: Float32Array

    @property
    def count(self) -> int:
        """
        Number of gallery descriptors.

        Returns
        -------
        int
            Row count of ``matrix``.
        """
        return int(self.matrix.shape[0])

    @property
    def width(self) -> int:
        """
        Width of the projected descriptors.

        Returns
        -------
        int
            Column count of ``matrix``.
        """
        return int(self.matrix.shape[1])
