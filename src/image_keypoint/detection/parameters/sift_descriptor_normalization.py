from __future__ import annotations

from enum import Enum

import numpy as np
from array_type import Float32Array


class SiftDescriptorNormalization(Enum):
    """
    How SIFT descriptors are normalized before they are compared.

    Attributes
    ----------
    L2 : SiftDescriptorNormalization
        OpenCV's descriptors as computed: unit length, clipped and scaled to 512, so
        Euclidean distances weigh the large bins of the histograms most. The default.
    ROOT : SiftDescriptorNormalization
        RootSIFT (Arandjelovic and Zisserman, 2012): each descriptor divided by its
        L1 norm and square-rooted, so the Euclidean distance between two descriptors
        becomes the Hellinger distance between their histograms, which weighs small
        bins fairly and matches better. The descriptors have unit length, so a
        distance bound lies in ``[0, sqrt(2)]``. COLMAP's default.
    """

    L2 = "l2"
    ROOT = "root"

    def apply(self, descriptors: Float32Array) -> Float32Array:
        """
        Return the descriptors with this normalization, shape ``(K, 128)``.

        Parameters
        ----------
        descriptors : Float32Array
            SIFT descriptors as OpenCV computes them, non-negative, shape ``(K, 128)``.

        Returns
        -------
        Float32Array
            The normalized descriptors; the input itself under ``L2``.
        """
        match self:
            case SiftDescriptorNormalization.L2:
                return descriptors
            case SiftDescriptorNormalization.ROOT:
                sums = np.sum(descriptors, axis=1, keepdims=True, dtype=np.float32)
                # A descriptor of zeros has no histogram to normalize and stays zero.
                scales = np.divide(
                    np.float32(1.0),
                    sums,
                    out=np.zeros_like(sums),
                    where=sums > 0.0,
                )
                root: Float32Array = np.sqrt(descriptors * scales)
                return root
