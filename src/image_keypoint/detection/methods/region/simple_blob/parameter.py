from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import cast

import cv2
from parameter_validator import ParameterValidator

from ....feature2d import BackendArguments, Feature2DParameters, OpenCVNamespace
from ....method import DetectionMethod


@dataclass(frozen=True)
class SimpleBlobParameters(Feature2DParameters, method=DetectionMethod.SIMPLE_BLOB):
    """
    Configuration of the SimpleBlob detector.

    The detector binarises the image at a series of thresholds, groups the blobs that
    persist across them, and reports the centre of each group. The filters below are
    applied to those groups. Only the area filter is on by default, with OpenCV's own
    range. OpenCV additionally enables the convexity, inertia and colour filters, the
    last of which silently discards every light blob, so those are opt-in here.

    SimpleBlob reports blob centres rather than descriptors. Set ``is_brief_applied``
    to make them matchable.

    Attributes
    ----------
    min_threshold : float
        First binarisation threshold.
    max_threshold : float
        Last binarisation threshold.
    threshold_step : float
        Step between consecutive binarisation thresholds.
    min_repeatability : int
        Number of consecutive thresholds a blob must survive to be reported.
    min_distance_between_blobs : float
        Smallest allowed distance in pixels between two reported centres.
    is_area_filtered : bool
        Whether to reject blobs outside ``[min_area, max_area]``.
    min_area : float
        Smallest blob area in pixels. Ignored unless ``is_area_filtered`` is set.
    max_area : float
        Largest blob area in pixels. Ignored unless ``is_area_filtered`` is set.
    is_circularity_filtered : bool
        Whether to reject blobs outside ``[min_circularity, max_circularity]``, where
        circularity is ``4 * pi * area / perimeter ** 2``.
    min_circularity : float
        Smallest allowed circularity. Ignored unless ``is_circularity_filtered`` is set.
    max_circularity : float
        Largest allowed circularity. Ignored unless ``is_circularity_filtered`` is set.
    is_convexity_filtered : bool
        Whether to reject blobs outside ``[min_convexity, max_convexity]``, where
        convexity is the ratio of blob area to convex hull area.
    min_convexity : float
        Smallest allowed convexity. Ignored unless ``is_convexity_filtered`` is set.
    max_convexity : float
        Largest allowed convexity. Ignored unless ``is_convexity_filtered`` is set.
    is_inertia_filtered : bool
        Whether to reject blobs outside ``[min_inertia_ratio, max_inertia_ratio]``,
        where the inertia ratio measures elongation and reaches ``1.0`` for a circle.
    min_inertia_ratio : float
        Smallest allowed inertia ratio. Ignored unless ``is_inertia_filtered`` is set.
    max_inertia_ratio : float
        Largest allowed inertia ratio. Ignored unless ``is_inertia_filtered`` is set.
    is_color_filtered : bool
        Whether to keep only blobs whose centre intensity equals ``blob_color``.
    blob_color : int
        Intensity a blob centre must have. ``0`` keeps dark blobs, ``255`` light ones.
        Ignored unless ``is_color_filtered`` is set.
    """

    min_threshold: float = 50.0
    max_threshold: float = 220.0
    threshold_step: float = 10.0
    min_repeatability: int = 2
    min_distance_between_blobs: float = 10.0
    is_area_filtered: bool = True
    min_area: float = 25.0
    max_area: float = 5000.0
    is_circularity_filtered: bool = False
    min_circularity: float = 0.8
    max_circularity: float = 1.0
    is_convexity_filtered: bool = False
    min_convexity: float = 0.95
    max_convexity: float = 1.0
    is_inertia_filtered: bool = False
    min_inertia_ratio: float = 0.1
    max_inertia_ratio: float = 1.0
    is_color_filtered: bool = False
    blob_color: int = 0

    def __post_init__(self) -> None:
        super().__post_init__()
        ParameterValidator.require_finite_numbers(
            min_threshold=self.min_threshold,
            max_threshold=self.max_threshold,
            threshold_step=self.threshold_step,
            min_distance_between_blobs=self.min_distance_between_blobs,
            min_area=self.min_area,
            max_area=self.max_area,
            min_circularity=self.min_circularity,
            max_circularity=self.max_circularity,
            min_convexity=self.min_convexity,
            max_convexity=self.max_convexity,
            min_inertia_ratio=self.min_inertia_ratio,
            max_inertia_ratio=self.max_inertia_ratio,
        )
        ParameterValidator.require_integers(
            min_repeatability=self.min_repeatability,
            blob_color=self.blob_color,
        )
        ParameterValidator.require_booleans(
            is_area_filtered=self.is_area_filtered,
            is_circularity_filtered=self.is_circularity_filtered,
            is_convexity_filtered=self.is_convexity_filtered,
            is_inertia_filtered=self.is_inertia_filtered,
            is_color_filtered=self.is_color_filtered,
        )
        if self.max_threshold <= self.min_threshold:
            raise ValueError(
                "max_threshold must be greater than min_threshold, got "
                f"{self.max_threshold} and {self.min_threshold}"
            )
        if self.threshold_step <= 0.0:
            raise ValueError(f"threshold_step must be positive, got {self.threshold_step}")
        if self.min_repeatability < 1:
            raise ValueError(f"min_repeatability must be at least 1, got {self.min_repeatability}")
        if self.min_distance_between_blobs < 0.0:
            raise ValueError(
                "min_distance_between_blobs must not be negative, got "
                f"{self.min_distance_between_blobs}"
            )
        for low_name, low, high_name, high in (
            ("min_area", self.min_area, "max_area", self.max_area),
            (
                "min_circularity",
                self.min_circularity,
                "max_circularity",
                self.max_circularity,
            ),
            ("min_convexity", self.min_convexity, "max_convexity", self.max_convexity),
            (
                "min_inertia_ratio",
                self.min_inertia_ratio,
                "max_inertia_ratio",
                self.max_inertia_ratio,
            ),
        ):
            if high < low:
                raise ValueError(f"{high_name} must not be below {low_name}, got {high} and {low}")
        if not 0 <= self.blob_color <= 255:
            raise ValueError(f"blob_color must lie in [0, 255], got {self.blob_color}")

    def backend_arguments(self) -> BackendArguments:
        """
        Field values for ``cv2.SimpleBlobDetector_Params``.

        Unlike the other methods, SimpleBlob is configured through a parameter object
        rather than factory keywords, so these names address fields of that object.

        Returns
        -------
        BackendArguments
            Field values named as ``cv2.SimpleBlobDetector_Params`` declares them.
        """
        return {
            "minThreshold": self.min_threshold,
            "maxThreshold": self.max_threshold,
            "thresholdStep": self.threshold_step,
            "minRepeatability": self.min_repeatability,
            "minDistBetweenBlobs": self.min_distance_between_blobs,
            "filterByArea": self.is_area_filtered,
            "minArea": self.min_area,
            "maxArea": self.max_area,
            "filterByCircularity": self.is_circularity_filtered,
            "minCircularity": self.min_circularity,
            "maxCircularity": self.max_circularity,
            "filterByConvexity": self.is_convexity_filtered,
            "minConvexity": self.min_convexity,
            "maxConvexity": self.max_convexity,
            "filterByInertia": self.is_inertia_filtered,
            "minInertiaRatio": self.min_inertia_ratio,
            "maxInertiaRatio": self.max_inertia_ratio,
            "filterByColor": self.is_color_filtered,
            "blobColor": self.blob_color,
        }

    def create_backend(self) -> cv2.Feature2D:
        """
        Instantiate ``cv2.SimpleBlobDetector`` from a populated parameter object.

        Returns
        -------
        cv2.Feature2D
            Detector built with :meth:`backend_arguments` applied to
            ``cv2.SimpleBlobDetector_Params``.

        Raises
        ------
        RuntimeError
            If the installed OpenCV build does not provide SimpleBlob.
        """
        parameter_class = cast(
            Callable[[], object],
            OpenCVNamespace.attribute("SimpleBlobDetector_Params", "SimpleBlob parameters"),
        )
        factory = cast(
            Callable[[object], cv2.Feature2D],
            OpenCVNamespace.attribute("SimpleBlobDetector_create", "SimpleBlob"),
        )
        backend_parameters = parameter_class()
        for name, value in self.backend_arguments().items():
            setattr(backend_parameters, name, value)
        return factory(backend_parameters)
