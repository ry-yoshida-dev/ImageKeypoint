from __future__ import annotations

from abc import abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING

import cv2
from parameter_validator import ParameterValidator

from ...type_alias import DescriptorArray
from ..parameter import DetectionParameters
from .factory import Feature2DFactory

if TYPE_CHECKING:
    from .detector import Feature2DDetector

type BackendArguments = dict[str, int | float | bool]


@dataclass(frozen=True)
class Feature2DParameters(DetectionParameters):
    """
    Settings shared by every method OpenCV drives through ``cv2.Feature2D``.

    Subclasses supply their own options through :meth:`backend_arguments`, which is
    handed straight to the OpenCV factory. Nothing configurable is dropped on the way:
    a value set here is a value the backend receives.

    Attributes
    ----------
    is_brief_applied : bool
        Whether to describe this method's keypoints with BRIEF, which makes a detector
        that produces no descriptors matchable and replaces the descriptors of one that
        does. Requires an OpenCV build with ``xfeatures2d`` and a method for which
        ``DetectionMethod.is_brief_supported`` holds.
    brief_descriptor_bytes : int
        Length of a BRIEF descriptor in bytes. One of 16, 32 or 64. Ignored when
        ``is_brief_applied`` is ``False``.
    is_brief_oriented : bool
        Whether BRIEF should rotate its sampling pattern by the keypoint orientation.
        Only useful behind a method that estimates one, such as ORB or BRISK. Ignored
        when ``is_brief_applied`` is ``False``.
    """

    is_brief_applied: bool = False
    brief_descriptor_bytes: int = 32
    is_brief_oriented: bool = False

    def __post_init__(self) -> None:
        super().__post_init__()
        ParameterValidator.require_booleans(
            is_brief_applied=self.is_brief_applied,
            is_brief_oriented=self.is_brief_oriented,
        )
        ParameterValidator.require_integers(brief_descriptor_bytes=self.brief_descriptor_bytes)
        if self.is_brief_applied and not self.method.is_brief_supported:
            supported = ", ".join(
                candidate.value for candidate in type(self.method) if candidate.is_brief_supported
            )
            raise ValueError(
                f"BRIEF descriptors are not available for {self.method.value}. "
                f"Supported methods: {supported}"
            )
        if self.brief_descriptor_bytes not in (16, 32, 64):
            raise ValueError(
                f"brief_descriptor_bytes must be 16, 32 or 64, got {self.brief_descriptor_bytes}"
            )

    @abstractmethod
    def backend_arguments(self) -> BackendArguments:
        """
        Keyword arguments for this method's OpenCV factory.

        Returns
        -------
        BackendArguments
            Arguments named exactly as the ``cv2`` factory declares them.
        """

    def transform_descriptors(self, descriptors: DescriptorArray) -> DescriptorArray:
        """
        Post-process the descriptors the method itself computed.

        BRIEF descriptors are not passed through here. The default keeps the
        descriptors as OpenCV computed them; a method with a choice of normalization,
        such as SIFT, applies it.

        Parameters
        ----------
        descriptors : DescriptorArray
            Descriptors with shape ``(K, D)``.

        Returns
        -------
        DescriptorArray
            The descriptors to report.
        """
        return descriptors

    def create_backend(self) -> cv2.Feature2D:
        """
        Instantiate the OpenCV detector these parameters configure.

        Returns
        -------
        cv2.Feature2D
            Detector built with :meth:`backend_arguments` applied.

        Raises
        ------
        RuntimeError
            If the installed OpenCV build does not provide the factory.
        """
        return Feature2DFactory.create_detector(self.method, self.backend_arguments())

    def create_brief_extractor(self) -> cv2.Feature2D:
        """
        Instantiate the BRIEF descriptor extractor these parameters configure.

        Returns
        -------
        cv2.Feature2D
            BRIEF extractor built with the configured descriptor length.

        Raises
        ------
        RuntimeError
            If the installed OpenCV build does not provide BRIEF.
        """
        return Feature2DFactory.create_brief_extractor(
            {
                "bytes": self.brief_descriptor_bytes,
                "use_orientation": self.is_brief_oriented,
            }
        )

    def build_detector(self) -> Feature2DDetector:
        """
        Build the detector these parameters configure.

        Returns
        -------
        Feature2DDetector
            Detector bound to this configuration.
        """
        from .detector import Feature2DDetector

        return Feature2DDetector(parameters=self)
