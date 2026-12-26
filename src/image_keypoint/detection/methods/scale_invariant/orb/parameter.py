from __future__ import annotations

from dataclasses import dataclass

from parameter_validator import ParameterValidator

from ....feature2d import BackendArguments, Feature2DParameters
from ....method import DetectionMethod
from .score_type import OrbScoreType

DEFAULT_FEATURE_COUNT = 500


@dataclass(frozen=True)
class OrbParameters(Feature2DParameters, method=DetectionMethod.ORB):
    """
    Configuration of the ORB detector and descriptor.

    ORB caps its own output at ``feature_count``, and that cap is the real one: setting
    ``max_keypoints`` higher cannot recover features ORB never produced. Raise
    ``feature_count`` instead.

    Attributes
    ----------
    feature_count : int
        Maximum number of features ORB retains. OpenCV's own default is 500.
    scale_factor_per_level : float
        Pyramid decimation ratio between consecutive levels, greater than ``1.0``.
        Values near ``1.0`` need more levels to cover the same scale range; large
        values degrade matching. Distinct from ``scale_factor``, which resizes the
        input image before detection.
    level_count : int
        Number of pyramid levels.
    edge_threshold : int
        Border in pixels where no features are detected. Should roughly match
        ``patch_size``.
    first_level : int
        Pyramid level the input image is placed at. Levels before it are upsampled.
    point_pair_count : int
        Number of points used to produce each element of the oriented BRIEF descriptor.
        One of 2, 3 or 4. Values above 2 make the descriptor comparable with Hamming
        distance over 2 bits per element.
    score_type : OrbScoreType
        Measure used to rank candidate keypoints.
    patch_size : int
        Side length of the patch the oriented BRIEF descriptor samples from.
    fast_threshold : int
        Intensity difference a pixel must exceed in the FAST segment test.
    """

    feature_count: int = DEFAULT_FEATURE_COUNT
    scale_factor_per_level: float = 1.2
    level_count: int = 8
    edge_threshold: int = 31
    first_level: int = 0
    point_pair_count: int = 2
    score_type: OrbScoreType = OrbScoreType.HARRIS
    patch_size: int = 31
    fast_threshold: int = 20

    def __post_init__(self) -> None:
        super().__post_init__()
        ParameterValidator.require_integers(
            feature_count=self.feature_count,
            level_count=self.level_count,
            edge_threshold=self.edge_threshold,
            first_level=self.first_level,
            point_pair_count=self.point_pair_count,
            patch_size=self.patch_size,
            fast_threshold=self.fast_threshold,
        )
        ParameterValidator.require_finite_numbers(
            scale_factor_per_level=self.scale_factor_per_level,
        )
        ParameterValidator.require_instances(OrbScoreType, score_type=self.score_type)
        if self.feature_count <= 0:
            raise ValueError(f"feature_count must be positive, got {self.feature_count}")
        if self.scale_factor_per_level <= 1.0:
            raise ValueError(
                f"scale_factor_per_level must be greater than 1, got {self.scale_factor_per_level}"
            )
        if self.level_count <= 0:
            raise ValueError(f"level_count must be positive, got {self.level_count}")
        if self.edge_threshold < 0:
            raise ValueError(f"edge_threshold must not be negative, got {self.edge_threshold}")
        if self.first_level < 0:
            raise ValueError(f"first_level must not be negative, got {self.first_level}")
        if self.point_pair_count not in (2, 3, 4):
            raise ValueError(f"point_pair_count must be 2, 3 or 4, got {self.point_pair_count}")
        if self.patch_size <= 0:
            raise ValueError(f"patch_size must be positive, got {self.patch_size}")
        if self.fast_threshold < 0:
            raise ValueError(f"fast_threshold must not be negative, got {self.fast_threshold}")

    def backend_arguments(self) -> BackendArguments:
        """
        Keyword arguments for ``cv2.ORB_create``.

        Returns
        -------
        BackendArguments
            Arguments named as the OpenCV factory declares them.
        """
        return {
            "nfeatures": self.feature_count,
            "scaleFactor": self.scale_factor_per_level,
            "nlevels": self.level_count,
            "edgeThreshold": self.edge_threshold,
            "firstLevel": self.first_level,
            "WTA_K": self.point_pair_count,
            "scoreType": self.score_type.cv2_flag,
            "patchSize": self.patch_size,
            "fastThreshold": self.fast_threshold,
        }
