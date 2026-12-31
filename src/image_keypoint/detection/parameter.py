from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from importlib import import_module
from typing import TYPE_CHECKING, ClassVar

from parameter_validator import ParameterValidator

from ..image_processing import ImageScaler, Interpolation
from ..learned_extra import LearnedExtra
from .method import DetectionMethod

if TYPE_CHECKING:
    from .protocol import KeypointDetector


@dataclass(frozen=True)
class DetectionParameters(ABC):
    """
    Settings every detector shares, regardless of which backend drives it.

    This class is abstract: each detection method has its own subclass carrying that
    method's own options, so a setting that reaches this package always reaches the
    OpenCV call behind it. Each concrete subclass names its method in the class
    statement, such as
    ``class SiftParameters(Feature2DParameters, method=DetectionMethod.SIFT)``, which
    registers it so that :meth:`type_of` finds the parameter class of a method.

    Attributes
    ----------
    method : DetectionMethod
        Algorithm the subclass configures. A class attribute, not a field.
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

    method: ClassVar[DetectionMethod]
    _types: ClassVar[dict[DetectionMethod, type[DetectionParameters]]] = {}

    scale_factor: float = 1.0
    interpolation: Interpolation = Interpolation.LINEAR
    max_keypoints: int | None = None

    def __init_subclass__(cls, *, method: DetectionMethod | None = None) -> None:
        super().__init_subclass__()
        if method is None:
            return
        if method in DetectionParameters._types:
            raise TypeError(f"{method.value} already has parameters")
        cls.method = method
        DetectionParameters._types[method] = cls

    def __post_init__(self) -> None:
        ParameterValidator.require_finite_numbers(scale_factor=self.scale_factor)
        ParameterValidator.require_instances(Interpolation, interpolation=self.interpolation)
        ParameterValidator.require_integers(max_keypoints=self.max_keypoints)
        if self.scale_factor <= 0.0:
            raise ValueError(f"scale_factor must be positive, got {self.scale_factor}")
        if self.max_keypoints is not None and self.max_keypoints <= 0:
            raise ValueError(f"max_keypoints must be positive when set, got {self.max_keypoints}")

    @staticmethod
    def type_of(method: DetectionMethod) -> type[DetectionParameters]:
        """
        Get the parameter class of a method.

        Parameters
        ----------
        method : DetectionMethod
            The method.

        Returns
        -------
        type[DetectionParameters]
            The registered parameter class.

        Raises
        ------
        ImportError
            If the method is learned and the ``learned`` extra is not installed.
        """
        if method.is_learned:
            # Imported on first use, as these classes need the packages of the extra.
            LearnedExtra.require()
            _ = import_module(".methods.learned", __package__)
        return DetectionParameters._types[method]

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
    def build_detector(self) -> KeypointDetector:
        """
        Build the detector these parameters configure.

        Returns
        -------
        KeypointDetector
            Detector bound to this configuration.
        """
