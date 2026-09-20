from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ...descriptor import DistanceMetric
from ...type_alias import DescriptorArray, Float32Array

BITS_PER_BYTE = 8


@dataclass(frozen=True)
class DistanceCalculator:
    """
    Full descriptor distance matrices computed as matrix products.

    Both supported metrics are rewritten so that the pairwise term is a single matrix
    product, which hands the work to the BLAS implementation NumPy is linked against
    instead of looping in Python:

    - Euclidean distance uses ``|a - b|^2 = |a|^2 + |b|^2 - 2 a . b``.
    - Hamming distance uses ``popcount(a XOR b) = popcount(a) + popcount(b) -
      2 popcount(a AND b)``, where the bits are unpacked so that ``popcount(a AND b)``
      is itself a matrix product.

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
        match self.metric:
            case DistanceMetric.L2:
                return self._compute_euclidean(query_descriptors, gallery_descriptors)
            case DistanceMetric.HAMMING:
                return self._compute_hamming(query_descriptors, gallery_descriptors)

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

    @staticmethod
    def _compute_euclidean(
        query_descriptors: DescriptorArray,
        gallery_descriptors: DescriptorArray,
    ) -> Float32Array:
        """
        Compute Euclidean distances through the squared-norm identity.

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
        """
        query = np.ascontiguousarray(query_descriptors, dtype=np.float32)
        gallery = np.ascontiguousarray(gallery_descriptors, dtype=np.float32)
        squared = query @ gallery.T
        squared *= np.float32(-2.0)
        squared += np.einsum("ij,ij->i", query, query)[:, np.newaxis]
        squared += np.einsum("ij,ij->i", gallery, gallery)[np.newaxis, :]
        np.maximum(squared, np.float32(0.0), out=squared)
        return np.sqrt(squared, out=squared)

    @staticmethod
    def _compute_hamming(
        query_descriptors: DescriptorArray,
        gallery_descriptors: DescriptorArray,
    ) -> Float32Array:
        """
        Compute Hamming distances through the bitwise-and identity.

        Parameters
        ----------
        query_descriptors : DescriptorArray
            Packed binary query descriptors with shape ``(M, D)`` and ``uint8`` values.
        gallery_descriptors : DescriptorArray
            Packed binary gallery descriptors with shape ``(N, D)`` and ``uint8`` values.

        Returns
        -------
        Float32Array
            Distance matrix with shape ``(M, N)``, holding differing bit counts.
        """
        query_bits = DistanceCalculator._unpack_bits(query_descriptors)
        gallery_bits = DistanceCalculator._unpack_bits(gallery_descriptors)
        shared = query_bits @ gallery_bits.T
        shared *= np.float32(-2.0)
        shared += query_bits.sum(axis=1)[:, np.newaxis]
        shared += gallery_bits.sum(axis=1)[np.newaxis, :]
        return shared

    @staticmethod
    def _unpack_bits(descriptors: DescriptorArray) -> Float32Array:
        """
        Expand packed bytes into one ``float32`` column per bit.

        Parameters
        ----------
        descriptors : DescriptorArray
            Packed binary descriptors with shape ``(N, D)``.

        Returns
        -------
        Float32Array
            Bit matrix with shape ``(N, D * 8)`` holding ``0.0`` and ``1.0``.
        """
        packed = np.ascontiguousarray(descriptors, dtype=np.uint8)
        return np.unpackbits(packed, axis=1).astype(np.float32)
