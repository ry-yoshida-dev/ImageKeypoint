from __future__ import annotations

from collections.abc import Callable
from typing import cast

import cv2

from ..method import DetectionMethod

FACTORY_NAMES: dict[DetectionMethod, str] = {
    DetectionMethod.SIFT: "SIFT_create",
    DetectionMethod.ORB: "ORB_create",
    DetectionMethod.BRISK: "BRISK_create",
    DetectionMethod.AKAZE: "AKAZE_create",
    DetectionMethod.KAZE: "KAZE_create",
    DetectionMethod.FAST: "FastFeatureDetector_create",
    DetectionMethod.AGAST: "AgastFeatureDetector_create",
    DetectionMethod.MSER: "MSER_create",
    DetectionMethod.SIMPLE_BLOB: "SimpleBlobDetector_create",
}
BRIEF_FACTORY_NAME = "BriefDescriptorExtractor_create"


class Feature2DResolver:
    """
    Locates OpenCV feature factories across builds.

    OpenCV 5.0 moved BRISK, KAZE, AKAZE, AGAST and BRIEF out of the top-level ``cv2``
    namespace into ``cv2.xfeatures2d``, and some wheels omit ``xfeatures2d`` entirely.
    This resolver looks in both namespaces and raises a message naming the build when a
    factory is genuinely absent, instead of failing at import time.
    """

    @staticmethod
    def create_detector(method: DetectionMethod) -> cv2.Feature2D:
        """
        Instantiate the OpenCV detector for a method.

        Parameters
        ----------
        method : DetectionMethod
            Method to instantiate. Must be backed by ``cv2.Feature2D``.

        Returns
        -------
        cv2.Feature2D
            Freshly created detector.

        Raises
        ------
        ValueError
            If the method is not backed by ``cv2.Feature2D``.
        RuntimeError
            If the installed OpenCV build does not provide the factory.
        """
        factory_name = FACTORY_NAMES.get(method)
        if factory_name is None:
            raise ValueError(f"{method.value} is not backed by cv2.Feature2D")
        return Feature2DResolver._resolve(factory_name, method.value)()

    @staticmethod
    def create_brief_extractor() -> cv2.Feature2D:
        """
        Instantiate the BRIEF descriptor extractor.

        Returns
        -------
        cv2.Feature2D
            Freshly created BRIEF extractor.

        Raises
        ------
        RuntimeError
            If the installed OpenCV build does not provide BRIEF.
        """
        return Feature2DResolver._resolve(BRIEF_FACTORY_NAME, "BRIEF")()

    @staticmethod
    def _resolve(factory_name: str, label: str) -> Callable[[], cv2.Feature2D]:
        """
        Find a factory in ``cv2`` or ``cv2.xfeatures2d``.

        Parameters
        ----------
        factory_name : str
            Name of the OpenCV factory function.
        label : str
            Human-readable name used in the error message.

        Returns
        -------
        Callable[[], cv2.Feature2D]
            The factory function.

        Raises
        ------
        RuntimeError
            If neither namespace provides ``factory_name``.
        """
        factory = getattr(cv2, factory_name, None)
        if factory is None:
            extra_module = getattr(cv2, "xfeatures2d", None)
            factory = getattr(extra_module, factory_name, None)
        if factory is None:
            raise RuntimeError(
                f"{label} is unavailable in this OpenCV build (cv2 {cv2.__version__}). "
                f"Neither cv2.{factory_name} nor cv2.xfeatures2d.{factory_name} exists. "
                "Install a build that ships the opencv_contrib xfeatures2d module, or "
                "select a different DetectionMethod."
            )
        return cast(Callable[[], cv2.Feature2D], factory)
