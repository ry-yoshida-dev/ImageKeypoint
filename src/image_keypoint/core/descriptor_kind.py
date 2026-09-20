from __future__ import annotations

from enum import Enum

import numpy as np

from .distance_metric import DistanceMetric


class DescriptorKind(Enum):
    """
    Numerical family a descriptor block belongs to.

    Attributes
    ----------
    NONE : DescriptorKind
        The detector produces keypoints only and cannot be matched by descriptor.
    BINARY : DescriptorKind
        Packed bit strings stored as ``uint8`` and compared with Hamming distance.
    FLOAT : DescriptorKind
        Real-valued vectors stored as ``float32`` and compared with Euclidean distance.
    """

    NONE = "none"
    BINARY = "binary"
    FLOAT = "float"

    @property
    def is_matchable(self) -> bool:
        """
        Whether descriptors of this kind can be matched.

        Returns
        -------
        bool
            ``False`` only for ``NONE``.
        """
        return self is not DescriptorKind.NONE

    @property
    def distance_metric(self) -> DistanceMetric:
        """
        Distance metric that matches this descriptor family.

        Returns
        -------
        DistanceMetric
            Hamming for binary descriptors, Euclidean for float descriptors.

        Raises
        ------
        ValueError
            If the kind is ``NONE``, which has no descriptors to compare.
        """
        match self:
            case DescriptorKind.BINARY:
                return DistanceMetric.HAMMING
            case DescriptorKind.FLOAT:
                return DistanceMetric.L2
            case DescriptorKind.NONE:
                raise ValueError("DescriptorKind.NONE has no descriptors and therefore no metric")

    @property
    def numpy_dtype(self) -> np.dtype[np.uint8] | np.dtype[np.float32]:
        """
        Storage dtype expected for descriptors of this kind.

        Returns
        -------
        np.dtype[np.uint8] | np.dtype[np.float32]
            ``uint8`` for binary descriptors, ``float32`` for float descriptors.

        Raises
        ------
        ValueError
            If the kind is ``NONE``, which has no storage dtype.
        """
        match self:
            case DescriptorKind.BINARY:
                return np.dtype(np.uint8)
            case DescriptorKind.FLOAT:
                return np.dtype(np.float32)
            case DescriptorKind.NONE:
                raise ValueError("DescriptorKind.NONE has no storage dtype")

    @classmethod
    def of_descriptors(cls, descriptors: np.ndarray | None) -> DescriptorKind:
        """
        Infer the kind of an existing descriptor block from its dtype.

        Parameters
        ----------
        descriptors : np.ndarray | None
            Descriptor rows, or ``None`` when the detector produced no descriptors.

        Returns
        -------
        DescriptorKind
            ``NONE`` for ``None``, ``BINARY`` for integer dtypes, ``FLOAT`` otherwise.
        """
        if descriptors is None:
            return cls.NONE
        if np.issubdtype(descriptors.dtype, np.integer):
            return cls.BINARY
        return cls.FLOAT
