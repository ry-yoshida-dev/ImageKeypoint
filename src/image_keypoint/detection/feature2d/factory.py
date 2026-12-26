from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, cast

import cv2

from ..method import DetectionMethod
from .namespace import OpenCVNamespace

if TYPE_CHECKING:
    from .parameter import BackendArguments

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


class Feature2DFactory:
    """
    Instantiates OpenCV feature factories across builds.

    The factory is located with :class:`OpenCVNamespace`, which spans ``cv2`` and
    ``cv2.xfeatures2d``, and then called with the arguments the parameter class
    supplies. Every configurable value reaches the backend through this one call, so a
    setting cannot be silently dropped on the way.
    """

    @staticmethod
    def create_detector(
        method: DetectionMethod,
        arguments: BackendArguments,
    ) -> cv2.Feature2D:
        """
        Instantiate the OpenCV detector for a method.

        Parameters
        ----------
        method : DetectionMethod
            Method to instantiate. Must be backed by ``cv2.Feature2D``.
        arguments : BackendArguments
            Keyword arguments for the factory, named as OpenCV declares them.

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
        return Feature2DFactory._resolve(factory_name, method.value)(**arguments)

    @staticmethod
    def create_brief_extractor(arguments: BackendArguments) -> cv2.Feature2D:
        """
        Instantiate the BRIEF descriptor extractor.

        Parameters
        ----------
        arguments : BackendArguments
            Keyword arguments for the factory, named as OpenCV declares them.

        Returns
        -------
        cv2.Feature2D
            Freshly created BRIEF extractor.

        Raises
        ------
        RuntimeError
            If the installed OpenCV build does not provide BRIEF.
        """
        return Feature2DFactory._resolve(BRIEF_FACTORY_NAME, "BRIEF")(**arguments)

    @staticmethod
    def _resolve(factory_name: str, label: str) -> Callable[..., cv2.Feature2D]:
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
        Callable[..., cv2.Feature2D]
            The factory function.

        Raises
        ------
        RuntimeError
            If neither namespace provides ``factory_name``.
        """
        return cast(
            Callable[..., cv2.Feature2D],
            OpenCVNamespace.attribute(factory_name, label),
        )
