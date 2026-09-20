from __future__ import annotations

import numpy as np

from ...descriptor import DistanceMetric
from ...type_alias import DescriptorArray


class DescriptorConverter:
    """Dtype conversions the OpenCV matchers require for each metric."""

    @staticmethod
    def to_metric_dtype(
        descriptors: DescriptorArray,
        metric: DistanceMetric,
    ) -> DescriptorArray:
        """
        Convert descriptors to the dtype an OpenCV matcher expects for a metric.

        Parameters
        ----------
        descriptors : DescriptorArray
            Descriptor block with shape ``(N, D)``.
        metric : DistanceMetric
            Metric the matcher was configured with.

        Returns
        -------
        DescriptorArray
            Contiguous ``float32`` block for Euclidean distance, ``uint8`` for Hamming.
        """
        match metric:
            case DistanceMetric.L2:
                return np.ascontiguousarray(descriptors, dtype=np.float32)
            case DistanceMetric.HAMMING:
                return np.ascontiguousarray(descriptors, dtype=np.uint8)
