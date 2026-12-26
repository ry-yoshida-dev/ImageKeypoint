from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
from array_type import UInt8Array

from ...image_processing import ArrayNormalizer
from ...type_alias import DescriptorArray, ImageArray
from ..detector import Detector
from ..parameters import Feature2DParameters
from ..result import DetectionResult
from .feature2d_output import Feature2DOutput
from .keypoint_converter import Cv2KeypointConverter


@dataclass(repr=False, eq=False)
class Feature2DDetector(Detector[Feature2DParameters]):
    """
    Detector for every method OpenCV drives through ``cv2.Feature2D``.

    One class covers SIFT, ORB, BRISK, AKAZE, KAZE, FAST, AGAST, MSER and SimpleBlob;
    the method's own parameter class builds the backend, so each of them arrives fully
    configured. Whether descriptors are computed follows from the method: the detectors
    that carry their own descriptors use ``detectAndCompute``, the corner and blob
    detectors use ``detect``, and BRIEF is attached afterwards when
    ``Feature2DParameters.is_brief_applied`` is set. Descriptors the method computed
    itself pass through ``Feature2DParameters.transform_descriptors``, such as the
    RootSIFT normalization of SIFT.

    Attributes
    ----------
    parameters : Feature2DParameters
        Configuration of this detector, which also builds its OpenCV backend.
    backend : cv2.Feature2D
        OpenCV detector built during initialisation.
    brief_extractor : cv2.Feature2D | None
        BRIEF extractor, present only when ``parameters.is_brief_applied`` is set.
    """

    parameters: Feature2DParameters
    backend: cv2.Feature2D = field(init=False)
    brief_extractor: cv2.Feature2D | None = field(init=False, default=None)

    def __post_init__(self) -> None:
        if not self.parameters.method.is_feature2d_backed:
            raise ValueError(f"{self.parameters.method.value} is not backed by cv2.Feature2D")
        self.backend = self.parameters.create_backend()
        if self.parameters.is_brief_applied:
            self.brief_extractor = self.parameters.create_brief_extractor()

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
        output = self._run_backend(image, mask)
        if self.brief_extractor is not None:
            keypoints, descriptors = self.brief_extractor.compute(image, output.keypoints)
            output = Feature2DOutput(
                keypoints=keypoints,
                descriptors=self._as_descriptor_block(descriptors),
            )
        return DetectionResult(
            method=self.parameters.method,
            keypoints=Cv2KeypointConverter.to_keypoint_array(output.keypoints),
            descriptors=self._normalize_descriptors(output.descriptors, len(output.keypoints)),
        )

    def _run_backend(
        self,
        image: ImageArray,
        mask: UInt8Array | None,
    ) -> Feature2DOutput:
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
        Feature2DOutput
            Raw OpenCV keypoints and descriptors.
        """
        is_descriptor_needed = (
            self.parameters.method.is_descriptor_available and self.brief_extractor is None
        )
        if is_descriptor_needed:
            keypoints, descriptors = self.backend.detectAndCompute(image=image, mask=mask)
            block = self._as_descriptor_block(descriptors)
            return Feature2DOutput(
                keypoints=keypoints,
                descriptors=(
                    self.parameters.transform_descriptors(block)
                    if block is not None and len(block) > 0
                    else block
                ),
            )
        return Feature2DOutput(keypoints=self.backend.detect(image, mask), descriptors=None)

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

        Raises
        ------
        RuntimeError
            If the backend returned a descriptor block whose row count disagrees with
            the keypoints it reported alongside it.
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
