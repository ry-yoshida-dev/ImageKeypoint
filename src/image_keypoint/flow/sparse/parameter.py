from __future__ import annotations

from dataclasses import dataclass, field

import cv2
from parameter_validator import ParameterValidator

from ...detection import DetectionMethod, DetectionMethodConfig
from ..parameter import FlowParameters
from .algorithm import SparseFlowAlgorithm


@dataclass(frozen=True)
class SparseFlowParameters(FlowParameters):
    """
    Configuration of sparse keypoint tracking.

    Attributes
    ----------
    algorithm : SparseFlowAlgorithm
        Tracker to run.
    window_size : int
        Side length of the search window at each pyramid level.
    level_count : int
        Number of pyramid levels, including the original frame.
    max_iteration_count : int
        Iteration limit of the per-keypoint refinement.
    epsilon : float
        Displacement change below which refinement stops.
    min_eigen_threshold : float
        Smallest acceptable eigenvalue of the spatial gradient matrix. Keypoints below
        it are reported as untracked. Used by Lucas-Kanade, which also seeds RLOF.
    detection : DetectionMethodConfig
        Detector that seeds the keypoints to track when none are supplied. Defaults to
        Shi-Tomasi, the usual companion of Lucas-Kanade tracking.
    """

    algorithm: SparseFlowAlgorithm = SparseFlowAlgorithm.PYRAMIDAL_LUCAS_KANADE
    window_size: int = 21
    level_count: int = 3
    max_iteration_count: int = 30
    epsilon: float = 0.01
    min_eigen_threshold: float = 1e-4
    detection: DetectionMethodConfig = field(
        default_factory=lambda: DetectionMethodConfig(DetectionMethod.SHI_TOMASI)
    )

    def __post_init__(self) -> None:
        super().__post_init__()
        ParameterValidator.require_instances(SparseFlowAlgorithm, algorithm=self.algorithm)
        ParameterValidator.require_integers(
            window_size=self.window_size,
            level_count=self.level_count,
            max_iteration_count=self.max_iteration_count,
        )
        ParameterValidator.require_finite_numbers(
            epsilon=self.epsilon,
            min_eigen_threshold=self.min_eigen_threshold,
        )
        ParameterValidator.require_instances(DetectionMethodConfig, detection=self.detection)
        if self.window_size < 1:
            raise ValueError(f"window_size must be at least 1, got {self.window_size}")
        if self.level_count < 1:
            raise ValueError(f"level_count must be at least 1, got {self.level_count}")
        if self.max_iteration_count < 1:
            raise ValueError(
                f"max_iteration_count must be at least 1, got {self.max_iteration_count}"
            )
        if self.epsilon <= 0.0:
            raise ValueError(f"epsilon must be positive, got {self.epsilon}")
        if self.min_eigen_threshold < 0.0:
            raise ValueError(
                f"min_eigen_threshold must not be negative, got {self.min_eigen_threshold}"
            )

    @property
    def termination_criteria(self) -> tuple[int, int, float]:
        """
        Stopping rule for the per-keypoint refinement.

        Returns
        -------
        tuple[int, int, float]
            Criteria tuple accepted by the OpenCV sparse flow functions.
        """
        return (
            cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
            self.max_iteration_count,
            self.epsilon,
        )
