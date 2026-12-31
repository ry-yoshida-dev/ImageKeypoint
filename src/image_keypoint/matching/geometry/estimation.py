from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import BoolArray, Float64Array

from ...read_only_array import ReadOnlyArray
from .model import GeometricModel


@dataclass(frozen=True, eq=False)
class GeometricEstimation:
    """
    Outcome of fitting a geometric relation to matched coordinates.

    The fitted matrix is returned alongside the inlier mask rather than discarded, so a
    homography estimated to reject outliers can then be reused to warp an image.

    Attributes
    ----------
    model : GeometricModel
        Relation that was fitted.
    matrix : Float64Array
        Fitted matrix, with shape ``(3, 3)`` for a homography and ``(3, 3)`` or
        ``(9, 3)`` for a fundamental matrix, the latter when the seven-point solver
        returns several solutions.
    is_inlier : BoolArray
        Mask with shape ``(M,)``, ``True`` for the correspondences the fit accepted.
    """

    model: GeometricModel
    matrix: Float64Array
    is_inlier: BoolArray

    def __post_init__(self) -> None:
        matrix = np.ascontiguousarray(self.matrix, dtype=np.float64)
        is_inlier = np.ascontiguousarray(self.is_inlier, dtype=np.bool_).reshape(-1)
        if matrix.ndim != 2:
            raise ValueError(f"matrix must be 2-D, got shape {matrix.shape}")
        object.__setattr__(self, "matrix", ReadOnlyArray.view(matrix))
        object.__setattr__(self, "is_inlier", ReadOnlyArray.view(is_inlier))

    @property
    def inlier_count(self) -> int:
        """
        Number of accepted correspondences.

        Returns
        -------
        int
            Count of ``True`` entries in ``is_inlier``.
        """
        return int(np.count_nonzero(self.is_inlier))

    @property
    def inlier_ratio(self) -> float:
        """
        Fraction of correspondences the fit accepted.

        Returns
        -------
        float
            Value in ``[0, 1]``, or ``nan`` when there were no correspondences.
        """
        if self.is_inlier.shape[0] == 0:
            return float("nan")
        return self.inlier_count / int(self.is_inlier.shape[0])

    def __str__(self) -> str:
        """
        Compact single-line summary.

        Returns
        -------
        str
            Model, inlier count and inlier ratio.
        """
        return (
            f"GeometricEstimation(model={self.model.value}, "
            f"inliers={self.inlier_count}/{self.is_inlier.shape[0]}, "
            f"ratio={self.inlier_ratio:.3f})"
        )
