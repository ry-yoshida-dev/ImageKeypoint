from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import Float32Array

from .....descriptor import DistanceMetric
from .....type_alias import DescriptorArray
from .gallery_projection import GalleryProjection


@dataclass(frozen=True)
class DistanceCalculator:
    """
    Full descriptor distance matrices computed as matrix products.

    Both supported metrics are rewritten around the same identity, ``d(a, b) = a.a +
    b.b - 2 a.b``, so that the pairwise term is a single matrix product and the work
    goes to the BLAS implementation NumPy is linked against instead of looping in
    Python:

    - Euclidean distance uses ``|a - b|^2 = |a|^2 + |b|^2 - 2 a . b``.
    - Hamming distance uses ``popcount(a XOR b) = popcount(a) + popcount(b) -
      2 popcount(a AND b)``, where the bits are unpacked so that ``popcount(a AND b)``
      is itself a matrix product.

    Projecting a descriptor block is the expensive half for Hamming distance, where the
    block grows eightfold. :meth:`project` exposes that step so that a caller matching
    a large query block in slices can prepare the gallery once; :meth:`compute` is the
    one-shot form.

    The Euclidean path accumulates in ``float32``, so distances between long
    descriptors carry the usual rounding of that identity. Ordering is unaffected except
    between near-identical candidates.

    Attributes
    ----------
    metric : DistanceMetric
        Distance function to evaluate.
    """

    metric: DistanceMetric

    def compute(
        self,
        query_descriptors: DescriptorArray,
        gallery_descriptors: DescriptorArray,
    ) -> Float32Array:
        """
        Compute every query-to-gallery distance.

        Parameters
        ----------
        query_descriptors : DescriptorArray
            Query descriptors with shape ``(M, D)``.
        gallery_descriptors : DescriptorArray
            Gallery descriptors with shape ``(N, D)``.

        Returns
        -------
        Float32Array
            Distance matrix with shape ``(M, N)``.

        Raises
        ------
        ValueError
            If the descriptor blocks are not 2-D or their widths disagree.
        """
        self._validate(query_descriptors, gallery_descriptors)
        return self.compute_against(query_descriptors, self.project(gallery_descriptors))

    def project(self, descriptors: DescriptorArray) -> GalleryProjection:
        """
        Prepare a gallery block for repeated distance computation.

        Parameters
        ----------
        descriptors : DescriptorArray
            Gallery descriptors with shape ``(N, D)``.

        Returns
        -------
        GalleryProjection
            Projected block and its self products.

        Raises
        ------
        ValueError
            If the block is not 2-D.
        """
        if descriptors.ndim != 2:
            raise ValueError(f"descriptors must have shape (N, D), got {descriptors.shape}")
        matrix = self._project(descriptors)
        return GalleryProjection(
            matrix=matrix,
            self_products=np.einsum("ij,ij->i", matrix, matrix),
        )

    def compute_against(
        self,
        query_descriptors: DescriptorArray,
        gallery: GalleryProjection,
    ) -> Float32Array:
        """
        Compute the distances from a query block to an already projected gallery.

        Parameters
        ----------
        query_descriptors : DescriptorArray
            Query descriptors with shape ``(M, D)``.
        gallery : GalleryProjection
            Gallery prepared by :meth:`project`.

        Returns
        -------
        Float32Array
            Distance matrix with shape ``(M, N)``.

        Raises
        ------
        ValueError
            If the query block is not 2-D or does not match the projected width.
        """
        if query_descriptors.ndim != 2:
            raise ValueError(f"descriptors must have shape (N, D), got {query_descriptors.shape}")
        query = self._project(query_descriptors)
        if query.shape[1] != gallery.width:
            raise ValueError(
                "query and gallery descriptors must have the same width, got "
                f"{query.shape[1]} and {gallery.width}"
            )
        distances = query @ gallery.matrix.T
        distances *= np.float32(-2.0)
        distances += np.einsum("ij,ij->i", query, query)[:, np.newaxis]
        distances += gallery.self_products[np.newaxis, :]
        match self.metric:
            case DistanceMetric.L2:
                np.maximum(distances, np.float32(0.0), out=distances)
                return np.sqrt(distances, out=distances)
            case DistanceMetric.HAMMING:
                return distances

    def _project(self, descriptors: DescriptorArray) -> Float32Array:
        """
        Put a descriptor block into the form the matrix product runs against.

        Parameters
        ----------
        descriptors : DescriptorArray
            Descriptor block with shape ``(N, D)``.

        Returns
        -------
        Float32Array
            Real-valued block for Euclidean distance, one ``float32`` column per bit for
            Hamming distance.
        """
        match self.metric:
            case DistanceMetric.L2:
                return np.ascontiguousarray(descriptors, dtype=np.float32)
            case DistanceMetric.HAMMING:
                packed = np.ascontiguousarray(descriptors, dtype=np.uint8)
                return np.unpackbits(packed, axis=1).astype(np.float32)

    @staticmethod
    def _validate(
        query_descriptors: DescriptorArray,
        gallery_descriptors: DescriptorArray,
    ) -> None:
        """
        Check that two descriptor blocks can be compared.

        Parameters
        ----------
        query_descriptors : DescriptorArray
            Query descriptors.
        gallery_descriptors : DescriptorArray
            Gallery descriptors.

        Raises
        ------
        ValueError
            If either block is not 2-D or their widths disagree.
        """
        if query_descriptors.ndim != 2 or gallery_descriptors.ndim != 2:
            raise ValueError(
                "descriptors must have shape (N, D), got "
                f"{query_descriptors.shape} and {gallery_descriptors.shape}"
            )
        if query_descriptors.shape[1] != gallery_descriptors.shape[1]:
            raise ValueError(
                "query and gallery descriptors must have the same width, got "
                f"{query_descriptors.shape[1]} and {gallery_descriptors.shape[1]}"
            )
