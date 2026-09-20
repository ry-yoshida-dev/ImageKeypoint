from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from ...image_processing import ImageScaler, Interpolation
from ..method import DetectionMethod

if TYPE_CHECKING:
    from ..protocol import KeypointDetection


@dataclass
class DetectionParameters:
    """
    Settings shared by every detector, and the full configuration of the
    ``cv2.Feature2D`` methods.

    Harris and Shi-Tomasi extend this class with their own options; see
    :class:`HarrisParameters` and :class:`ShiTomasiParameters`.

    Attributes
    ----------
    method : DetectionMethod
        Algorithm to run.
    scale_factor : float
        Multiplier applied to the image before detection. Detection runs on the scaled
        working image and coordinates are mapped back to the input resolution, so a
        value below ``1.0`` trades keypoint precision for speed.
    interpolation : Interpolation
        Interpolation used when scaling the image.
    is_brief_applied : bool
        Whether to attach BRIEF descriptors to methods that produce none. Requires an
        OpenCV build with ``xfeatures2d`` and a method for which
        ``DetectionMethod.is_brief_supported`` holds.
    max_keypoints : int | None
        Optional cap on the number of keypoints returned, keeping the strongest by
        detector response. ``None`` returns every detection.
    image_scaler : ImageScaler
        Built during initialisation from ``scale_factor`` and ``interpolation``.
    """

    method: DetectionMethod = DetectionMethod.SIFT
    scale_factor: float = 1.0
    interpolation: Interpolation = Interpolation.LINEAR
    is_brief_applied: bool = False
    max_keypoints: int | None = None
    image_scaler: ImageScaler = field(init=False)

    def __post_init__(self) -> None:
        self._validate()
        self.image_scaler = ImageScaler(
            scale_factor=self.scale_factor,
            interpolation=self.interpolation,
        )

    def _validate(self) -> None:
        """
        Check the shared settings.

        Raises
        ------
        ValueError
            If ``scale_factor`` is not positive, if ``max_keypoints`` is not positive,
            or if BRIEF is requested for a method that cannot accept it.
        """
        if self.scale_factor <= 0.0:
            raise ValueError(f"scale_factor must be positive, got {self.scale_factor}")
        if self.max_keypoints is not None and self.max_keypoints <= 0:
            raise ValueError(f"max_keypoints must be positive when set, got {self.max_keypoints}")
        if self.is_brief_applied and not self.method.is_brief_supported:
            supported = ", ".join(
                candidate.value for candidate in DetectionMethod if candidate.is_brief_supported
            )
            raise ValueError(
                f"BRIEF descriptors are not available for {self.method.value}. "
                f"Supported methods: {supported}"
            )

    def build_detector(self) -> KeypointDetection:
        """
        Build the detector these parameters configure.

        The declared type is the :class:`KeypointDetection` protocol so that the
        method-specific subclasses can narrow it to their own detector. This class
        returns a ``Feature2DDetector``; construct that class directly when the
        concrete type is needed.

        Returns
        -------
        KeypointDetection
            Detector for the configured ``cv2.Feature2D`` method.

        Raises
        ------
        ValueError
            If ``method`` is Harris or Shi-Tomasi, which need their own parameter class
            and reject the plain base configuration.
        """
        if not self.method.is_feature2d_backed:
            raise ValueError(
                f"{self.method.value} needs {self.method.parameter_class.__name__} "
                "rather than DetectionParameters"
            )
        from ..detectors import Feature2DDetector

        return Feature2DDetector(parameters=self)
