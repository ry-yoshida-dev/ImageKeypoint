from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import cv2
import numpy as np

from ...image_processing import ArrayNormalizer
from ...type_alias import DescriptorArray, ImageArray, UInt8Array
from ..detector import Detector
from ..parameters import DetectionParameters
from ..result import DetectionResult
from .backend_resolver import Feature2DResolver
from .keypoint_converter import Cv2KeypointConverter


@dataclass(repr=False, eq=False)
class Feature2DDetector(Detector[DetectionParameters]):
    """
    Detector for every method OpenCV drives through ``cv2.Feature2D``.

    One class covers SIFT, ORB, BRISK, AKAZE, KAZE, FAST, AGAST, MSER and SimpleBlob.
    Whether descriptors are computed follows from the method: the detectors that carry
    their own descriptors use ``detectAndCompute``, the corner and blob detectors use
    ``detect``, and BRIEF is attached afterwards when
    ``DetectionParameters.is_brief_applied`` is set.

    Attributes
    ----------
    parameters : DetectionParameters
        Configuration of this detector.
    backend : cv2.Feature2D
        OpenCV detector built during initialisation.
    brief_extractor : cv2.Feature2D | None
        BRIEF extractor, present only when ``parameters.is_brief_applied`` is set.
    """

    parameters: DetectionParameters
    backend: cv2.Feature2D = field(init=False)
    brief_extractor: cv2.Feature2D | None = field(init=False, default=None)

    def __post_init__(self) -> None:
        if not self.parameters.method.is_feature2d_backed:
            raise ValueError(f"{self.parameters.method.value} is not backed by cv2.Feature2D")
        self.backend = Feature2DResolver.create_detector(self.parameters.method)
        if self.parameters.is_brief_applied:
            self.brief_extractor = Feature2DResolver.create_brief_extractor()

    def _detect_prepared(
        self,
        image: ImageArray,
        mask: UInt8Array | None,
    ) -> DetectionResult:
        """
        Run the OpenCV backend on a prepared image.

        Parameters
        ----------
        image : ImageArray
            Working image at detection resolution.
        mask : UInt8Array | None
            Working mask passed straight to OpenCV. Backends that ignore it are
            corrected by the mask pass in ``Detector.detect``.

        Returns
        -------
        DetectionResult
            Keypoints in working-image coordinates, with descriptors when available.
        """
        keypoints, descriptors = self._run_backend(image, mask)
        if self.brief_extractor is not None:
            brief_keypoints, brief_descriptors = self.brief_extractor.compute(image, keypoints)
            keypoints = brief_keypoints
            descriptors = self._as_descriptor_block(brief_descriptors)
        return DetectionResult(
            method=self.parameters.method,
            keypoints=Cv2KeypointConverter.to_keypoint_array(keypoints),
            descriptors=self._normalize_descriptors(descriptors, len(keypoints)),
        )

    def _run_backend(
        self,
        image: ImageArray,
        mask: UInt8Array | None,
    ) -> tuple[Sequence[cv2.KeyPoint], DescriptorArray | None]:
        """
        Call ``detect`` or ``detectAndCompute`` depending on the method.

        When BRIEF is enabled the descriptor step is skipped here, because BRIEF
        recomputes descriptors for the keypoints it keeps.

        Parameters
        ----------
        image : ImageArray
            Working image at detection resolution.
        mask : UInt8Array | None
            Working mask passed to OpenCV.

        Returns
        -------
        tuple[Sequence[cv2.KeyPoint], DescriptorArray | None]
            Raw OpenCV keypoints and descriptors.
        """
        is_descriptor_needed = (
            self.parameters.method.is_descriptor_available and self.brief_extractor is None
        )
        if is_descriptor_needed:
            keypoints, descriptors = self.backend.detectAndCompute(image=image, mask=mask)
            return keypoints, self._as_descriptor_block(descriptors)
        return self.backend.detect(image, mask), None

    @staticmethod
    def _as_descriptor_block(descriptors: cv2.typing.MatLike | None) -> DescriptorArray | None:
        """
        Give an OpenCV descriptor block the dtype its family implies.

        OpenCV describes the block loosely, as an array of some integer or floating
        dtype. Integer output is a packed bit string and float output a real-valued
        vector, so the block is normalised to ``uint8`` or ``float32`` accordingly.

        Parameters
        ----------
        descriptors : cv2.typing.MatLike | None
            Raw descriptor output.

        Returns
        -------
        DescriptorArray | None
            Descriptor block with a settled dtype, or ``None``.
        """
        if descriptors is None:
            return None
        block = np.asarray(descriptors)
        if np.issubdtype(block.dtype, np.integer):
            return ArrayNormalizer.to_uint8(block)
        return ArrayNormalizer.to_float32(block)

    @staticmethod
    def _normalize_descriptors(
        descriptors: DescriptorArray | None,
        keypoint_count: int,
    ) -> DescriptorArray | None:
        """
        Reduce OpenCV's descriptor output to a block or ``None``.

        OpenCV returns ``None`` when it computed nothing, but also an empty array in
        some paths. Both mean "no descriptors" and are reported as ``None`` so that
        callers have a single case to handle.

        Parameters
        ----------
        descriptors : DescriptorArray | None
            Raw descriptor output.
        keypoint_count : int
            Number of keypoints the descriptors must align with.

        Returns
        -------
        DescriptorArray | None
            Descriptor block with shape ``(keypoint_count, D)``, or ``None``.
        """
        if descriptors is None or descriptors.size == 0:
            return None
        block = np.atleast_2d(descriptors)
        if block.shape[0] != keypoint_count:
            raise RuntimeError(
                "OpenCV returned descriptors that do not align with its keypoints: "
                f"{block.shape[0]} rows for {keypoint_count} keypoints"
            )
        return block

    def __str__(self) -> str:
        """
        Compact single-line summary.

        Returns
        -------
        str
            Method and whether BRIEF is attached.
        """
        brief = ", brief=True" if self.brief_extractor is not None else ""
        return f"Feature2DDetector(method={self.parameters.method.value}{brief})"
