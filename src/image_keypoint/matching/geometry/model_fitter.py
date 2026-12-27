from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from array_type import Float32Array
from parameter_validator import ParameterValidator

from .estimation import GeometricEstimation
from .estimator import RobustEstimator
from .model import GeometricModel


@dataclass(frozen=True)
class GeometricModelFitter:
    """
    Robust geometric verification of matched coordinates.

    Attributes
    ----------
    model : GeometricModel
        Relation to fit. Use a homography for planar scenes and the fundamental matrix
        otherwise.
    estimator : RobustEstimator
        Robust fitting scheme.
    threshold : float
        Reprojection distance in pixels below which a correspondence counts as an
        inlier.
    confidence : float
        Probability the scheme aims for that its result is correct, in ``(0, 1)``.
    max_iterations : int
        Upper bound on sampling iterations.
    """

    model: GeometricModel = GeometricModel.FUNDAMENTAL
    estimator: RobustEstimator = RobustEstimator.MAGSAC
    threshold: float = 3.0
    confidence: float = 0.99
    max_iterations: int = 2000

    def __post_init__(self) -> None:
        ParameterValidator.require_instances(GeometricModel, model=self.model)
        ParameterValidator.require_instances(RobustEstimator, estimator=self.estimator)
        ParameterValidator.require_finite_numbers(threshold=self.threshold)
        ParameterValidator.require_open_unit_interval(confidence=self.confidence)
        ParameterValidator.require_integers(max_iterations=self.max_iterations)
        if self.threshold <= 0.0:
            raise ValueError(f"threshold must be positive, got {self.threshold}")
        if self.max_iterations < 1:
            raise ValueError(f"max_iterations must be at least 1, got {self.max_iterations}")

    def estimate(
        self,
        query_coordinates: Float32Array,
        gallery_coordinates: Float32Array,
    ) -> GeometricEstimation:
        """
        Fit the geometric relation and classify each correspondence.

        Parameters
        ----------
        query_coordinates : Float32Array
            Query-side positions with shape ``(M, 2)``.
        gallery_coordinates : Float32Array
            Gallery-side positions with shape ``(M, 2)``, aligned by row.

        Returns
        -------
        GeometricEstimation
            Fitted matrix and inlier mask.

        Raises
        ------
        ValueError
            If the coordinate blocks are misshapen, disagree in length, or hold fewer
            correspondences than the model needs.
        RuntimeError
            If the robust scheme found no consistent model. Loosen ``threshold``, fit a
            different ``model``, or supply better matches.
        """
        self._validate(query_coordinates, gallery_coordinates)
        matrix, mask = self._fit(query_coordinates, gallery_coordinates)
        if matrix is None or mask is None or mask.size == 0:
            raise RuntimeError(
                f"{self.estimator.value} found no consistent {self.model.value} for "
                f"{query_coordinates.shape[0]} correspondences at threshold "
                f"{self.threshold}"
            )
        return GeometricEstimation(
            model=self.model,
            matrix=np.asarray(matrix, dtype=np.float64),
            is_inlier=np.asarray(mask).reshape(-1) != 0,
        )

    def _validate(
        self,
        query_coordinates: Float32Array,
        gallery_coordinates: Float32Array,
    ) -> None:
        """
        Check that two coordinate blocks can be fitted.

        Parameters
        ----------
        query_coordinates : Float32Array
            Query-side positions.
        gallery_coordinates : Float32Array
            Gallery-side positions.

        Raises
        ------
        ValueError
            If either block is not ``(M, 2)``, if the lengths disagree, or if there are
            too few correspondences for the model.
        """
        for name, coordinates in (
            ("query_coordinates", query_coordinates),
            ("gallery_coordinates", gallery_coordinates),
        ):
            if coordinates.ndim != 2 or coordinates.shape[1] != 2:
                raise ValueError(f"{name} must have shape (M, 2), got {coordinates.shape}")
        if query_coordinates.shape[0] != gallery_coordinates.shape[0]:
            raise ValueError(
                "query_coordinates and gallery_coordinates must have the same length, "
                f"got {query_coordinates.shape[0]} and {gallery_coordinates.shape[0]}"
            )
        minimum = self.model.minimum_point_count
        if query_coordinates.shape[0] < minimum:
            raise ValueError(
                f"fitting a {self.model.value} needs at least {minimum} "
                f"correspondences, got {query_coordinates.shape[0]}"
            )

    def _fit(
        self,
        query_coordinates: Float32Array,
        gallery_coordinates: Float32Array,
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        """
        Call the OpenCV estimator for the configured model.

        Parameters
        ----------
        query_coordinates : Float32Array
            Query-side positions with shape ``(M, 2)``.
        gallery_coordinates : Float32Array
            Gallery-side positions with shape ``(M, 2)``.

        Returns
        -------
        tuple[np.ndarray | None, np.ndarray | None]
            Fitted matrix and raw inlier mask as OpenCV returns them.
        """
        method = self.estimator.cv2_flag(self.model)
        match self.model:
            case GeometricModel.FUNDAMENTAL:
                return cv2.findFundamentalMat(
                    points1=query_coordinates,
                    points2=gallery_coordinates,
                    method=method,
                    ransacReprojThreshold=self.threshold,
                    confidence=self.confidence,
                    maxIters=self.max_iterations,
                )
            case GeometricModel.HOMOGRAPHY:
                return cv2.findHomography(
                    srcPoints=query_coordinates,
                    dstPoints=gallery_coordinates,
                    method=method,
                    ransacReprojThreshold=self.threshold,
                    maxIters=self.max_iterations,
                    confidence=self.confidence,
                )
