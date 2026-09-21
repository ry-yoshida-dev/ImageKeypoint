from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING

from ...image_processing import ImageScaler, Interpolation
from ..method import DetectionMethod

if TYPE_CHECKING:
    from ..protocol import KeypointDetection


@dataclass(frozen=True)
class DetectionParameters(ABC):
    """
    Settings every detector shares, regardless of which backend drives it.

    This class is abstract: each detection method has its own subclass carrying that
    method's own options, so a setting that reaches this package always reaches the
    OpenCV call behind it. Pick the subclass named after the method, or read it from
    ``DetectionMethod.parameter_class``.

    Attributes
    ----------
    method : DetectionMethod
        Algorithm to run. Each subclass pins this to the method it configures.
    scale_factor : float
        Multiplier applied to the image before detection. Detection runs on the scaled
        working image and coordinates are mapped back to the input resolution, so a
        value below ``1.0`` trades keypoint precision for speed.
    interpolation : Interpolation
        Interpolation used when scaling the image.
    max_keypoints : int | None
        Optional cap applied to the keypoints this package returns, keeping the
        strongest by detector response, which also orders the result by descending
        response whether or not the cap binds. This is a cap on the result, not on the
        search: a method with its own feature budget, such as
        ``OrbParameters.feature_count``, should be limited there instead so that the
        detector itself does less work. ``None`` returns every detection in detector
        order.
    """

    method: DetectionMethod
    scale_factor: float = 1.0
    interpolation: Interpolation = Interpolation.LINEAR
    max_keypoints: int | None = None

    def __post_init__(self) -> None:
        if self.scale_factor <= 0.0:
            raise ValueError(f"scale_factor must be positive, got {self.scale_factor}")
        if self.max_keypoints is not None and self.max_keypoints <= 0:
            raise ValueError(f"max_keypoints must be positive when set, got {self.max_keypoints}")

    @property
    def image_scaler(self) -> ImageScaler:
        """
        Scaler mapping between input and working resolution.

        Derived from ``scale_factor`` and ``interpolation`` on every read rather than
        built once, so that it cannot be left describing settings the instance no longer
        holds. Building one is two field assignments and a comparison.

        Returns
        -------
        ImageScaler
            Scaler for this configuration.
        """
        return ImageScaler(
            scale_factor=self.scale_factor,
            interpolation=self.interpolation,
        )

    @abstractmethod
    def build_detector(self) -> KeypointDetection:
        """
        Build the detector these parameters configure.

        Returns
        -------
        KeypointDetection
            Detector bound to this configuration.
        """

    def _require_method(self, expected: DetectionMethod) -> None:
        """
        Check that ``method`` still names the algorithm this subclass configures.

        Parameters
        ----------
        expected : DetectionMethod
            Method this parameter class exists for.

        Raises
        ------
        ValueError
            If ``method`` was overridden with a different algorithm.
        """
        if self.method is not expected:
            raise ValueError(
                f"{type(self).__name__} configures {expected.value}, got method={self.method.value}"
            )
