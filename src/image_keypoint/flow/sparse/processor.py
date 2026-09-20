from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import cast

import cv2
import numpy as np

from ...detection import KeypointDetection, ShiTomasiParameters
from ...image_processing import ArrayNormalizer, GrayscaleConverter, ImageValidator
from ...type_alias import Float32Array, ImageArray, MaskArray, UInt8Array
from ..processor import FlowProcessor
from .algorithm import SparseFlowAlgorithm
from .parameter import SparseFlowParameters
from .result import SparseFlowResult
from .tracker_output import TrackerOutput


@dataclass(repr=False, eq=False)
class SparseFlow(FlowProcessor[SparseFlowParameters, SparseFlowResult]):
    """
    Sparse keypoint tracking between two frames.

    Keypoints to track come from ``detector`` by default, but :meth:`run` also accepts
    them directly, so a caller can track their own points, reuse the previous frame's
    tracked positions, or seed from any detector in this package. The mask constrains
    detection only and is ignored when keypoints are supplied.

    Attributes
    ----------
    parameters : SparseFlowParameters
        Configuration of the tracker.
    detector : KeypointDetection
        Detector used to seed keypoints when none are supplied. Defaults to Shi-Tomasi,
        the usual companion of Lucas-Kanade tracking.
    """

    parameters: SparseFlowParameters
    detector: KeypointDetection = field(
        default_factory=lambda: ShiTomasiParameters().build_detector()
    )

    def run(
        self,
        source_image: ImageArray,
        target_image: ImageArray,
        mask: MaskArray | None = None,
        source_coordinates: Float32Array | None = None,
    ) -> SparseFlowResult:
        """
        Track keypoints from one frame to the next.

        Parameters
        ----------
        source_image : ImageArray
            First frame, with shape ``(H, W)`` or ``(H, W, C)``.
        target_image : ImageArray
            Second frame, with the same spatial shape as ``source_image``.
        mask : MaskArray | None
            Optional mask with shape ``(H, W)`` in input-frame coordinates. Non-zero
            marks where keypoints may be detected. Ignored when ``source_coordinates``
            is given.
        source_coordinates : Float32Array | None
            Keypoints to track, with shape ``(N, 2)`` in input-frame coordinates. When
            ``None`` the detector supplies them.

        Returns
        -------
        SparseFlowResult
            Tracking outcome in input-frame coordinates, one row per keypoint.

        Raises
        ------
        ValueError
            If the frames are misshapen or disagree in size, if the mask does not match
            them, or if ``source_coordinates`` does not have shape ``(N, 2)``.
        """
        ImageValidator.validate_image_pair(source_image, target_image)
        height, width = source_image.shape[:2]
        if mask is not None:
            ImageValidator.validate_mask(mask, (height, width))

        origin_coordinates = self._resolve_source_coordinates(
            source_image,
            mask,
            source_coordinates,
        )
        if origin_coordinates.shape[0] == 0:
            return SparseFlowResult.empty()

        scaler = self.image_scaler
        working_coordinates = origin_coordinates * np.float32(scaler.scale_factor)
        tracked = self._track(
            self._prepare_frame(scaler.scale_image(source_image)),
            self._prepare_frame(scaler.scale_image(target_image)),
            working_coordinates,
        )
        return tracked.scaled(scaler.inverse_scale_factor)

    def _resolve_source_coordinates(
        self,
        source_image: ImageArray,
        mask: MaskArray | None,
        source_coordinates: Float32Array | None,
    ) -> Float32Array:
        """
        Decide which keypoints to track.

        Parameters
        ----------
        source_image : ImageArray
            First frame at input resolution.
        mask : MaskArray | None
            Detection mask at input resolution.
        source_coordinates : Float32Array | None
            Caller-supplied keypoints, or ``None`` to detect them.

        Returns
        -------
        Float32Array
            Keypoints with shape ``(N, 2)`` in input-frame coordinates.

        Raises
        ------
        ValueError
            If supplied keypoints do not have shape ``(N, 2)``.
        """
        if source_coordinates is None:
            return self.detector.detect(source_image, mask).keypoints.coordinates
        block = np.ascontiguousarray(source_coordinates, dtype=np.float32)
        if block.size == 0:
            return block.reshape(0, 2)
        if block.ndim != 2 or block.shape[1] != 2:
            raise ValueError(f"source_coordinates must have shape (N, 2), got {block.shape}")
        return block

    def _prepare_frame(self, image: ImageArray) -> ImageArray:
        """
        Convert a scaled frame into the channel layout the tracker needs.

        Parameters
        ----------
        image : ImageArray
            Frame already scaled to the working resolution.

        Returns
        -------
        ImageArray
            Three-channel frame for RLOF, single-channel for Lucas-Kanade.
        """
        grayscale = GrayscaleConverter.to_grayscale(image)
        if self.parameters.algorithm.is_color_required:
            return GrayscaleConverter.to_bgr(grayscale)
        return grayscale

    def _run_prepared(
        self,
        source_image: ImageArray,
        target_image: ImageArray,
        mask: UInt8Array | None,
        original_shape: tuple[int, int],
    ) -> SparseFlowResult:
        """
        Track keypoints detected on already prepared frames.

        This path exists to satisfy the base class. :meth:`run` is overridden so that
        callers can supply their own keypoints, and it does not call this method.

        Parameters
        ----------
        source_image : ImageArray
            Prepared first frame at working resolution.
        target_image : ImageArray
            Prepared second frame at working resolution.
        mask : UInt8Array | None
            Prepared detection mask at working resolution.
        original_shape : tuple[int, int]
            ``(height, width)`` of the input frames.

        Returns
        -------
        SparseFlowResult
            Tracking outcome in input-frame coordinates.
        """
        detected = self.detector.detect(source_image, mask).keypoints.coordinates
        if detected.shape[0] == 0:
            return SparseFlowResult.empty()
        tracked = self._track(source_image, target_image, detected)
        return tracked.scaled(self.image_scaler.inverse_scale_factor)

    def _track(
        self,
        source_image: ImageArray,
        target_image: ImageArray,
        source_coordinates: Float32Array,
    ) -> SparseFlowResult:
        """
        Run the configured tracker on prepared frames.

        Parameters
        ----------
        source_image : ImageArray
            Prepared first frame at working resolution.
        target_image : ImageArray
            Prepared second frame at working resolution.
        source_coordinates : Float32Array
            Keypoints with shape ``(N, 2)`` in working-frame coordinates.

        Returns
        -------
        SparseFlowResult
            Tracking outcome in working-frame coordinates.
        """
        tracking_points = ArrayNormalizer.to_float32(source_coordinates.reshape(-1, 1, 2))
        match self.parameters.algorithm:
            case SparseFlowAlgorithm.PYRAMIDAL_LUCAS_KANADE:
                output = self._run_lucas_kanade(
                    source_image,
                    target_image,
                    tracking_points,
                )
            case SparseFlowAlgorithm.RLOF:
                output = self._run_rlof(source_image, target_image, tracking_points)
        return SparseFlowResult(
            source_coordinates=tracking_points,
            target_coordinates=output.target_coordinates,
            is_tracked=output.status.reshape(-1) != 0,
            errors=output.errors.reshape(-1),
        )

    def _run_lucas_kanade(
        self,
        source_image: ImageArray,
        target_image: ImageArray,
        tracking_points: Float32Array,
    ) -> TrackerOutput:
        """
        Track with ``cv2.calcOpticalFlowPyrLK``.

        Parameters
        ----------
        source_image : ImageArray
            Prepared grayscale first frame.
        target_image : ImageArray
            Prepared grayscale second frame.
        tracking_points : Float32Array
            Keypoints with shape ``(N, 1, 2)``.

        Returns
        -------
        TrackerOutput
            Positions, status flags and errors from OpenCV.
        """
        target_points, status, errors = cv2.calcOpticalFlowPyrLK(
            prevImg=source_image,
            nextImg=target_image,
            prevPts=tracking_points,
            nextPts=tracking_points.copy(),
            winSize=(self.parameters.window_size, self.parameters.window_size),
            maxLevel=self.parameters.level_count - 1,
            criteria=self.parameters.termination_criteria,
            minEigThreshold=self.parameters.min_eigen_threshold,
        )
        return TrackerOutput(
            target_coordinates=ArrayNormalizer.to_float32(target_points),
            status=ArrayNormalizer.to_uint8(status),
            errors=ArrayNormalizer.to_float32(errors),
        )

    def _run_rlof(
        self,
        source_image: ImageArray,
        target_image: ImageArray,
        tracking_points: Float32Array,
    ) -> TrackerOutput:
        """
        Track with ``cv2.optflow.calcOpticalFlowSparseRLOF``.

        RLOF refines an existing estimate rather than starting from nothing, so
        Lucas-Kanade on the grayscale frames provides the initial positions.

        Parameters
        ----------
        source_image : ImageArray
            Prepared three-channel first frame.
        target_image : ImageArray
            Prepared three-channel second frame.
        tracking_points : Float32Array
            Keypoints with shape ``(N, 1, 2)``.

        Returns
        -------
        TrackerOutput
            Positions, status flags and errors from OpenCV.

        Raises
        ------
        RuntimeError
            If the installed OpenCV build has no ``optflow`` module.
        """
        tracker = self._resolve_rlof_tracker()
        initial = self._run_lucas_kanade(
            GrayscaleConverter.to_grayscale(source_image),
            GrayscaleConverter.to_grayscale(target_image),
            tracking_points,
        )
        target_points, status, errors = tracker(
            source_image,
            target_image,
            tracking_points,
            initial.target_coordinates.copy(),
        )
        return TrackerOutput(
            target_coordinates=ArrayNormalizer.to_float32(target_points),
            status=ArrayNormalizer.to_uint8(status),
            errors=ArrayNormalizer.to_float32(errors),
        )

    @staticmethod
    def _resolve_rlof_tracker() -> Callable[..., tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """
        Find the RLOF tracker in the installed OpenCV build.

        Returns
        -------
        Callable[..., tuple[np.ndarray, np.ndarray, np.ndarray]]
            ``cv2.optflow.calcOpticalFlowSparseRLOF``.

        Raises
        ------
        RuntimeError
            If the build has no ``optflow`` module.
        """
        optflow_module = getattr(cv2, "optflow", None)
        tracker = getattr(optflow_module, "calcOpticalFlowSparseRLOF", None)
        if tracker is None:
            raise RuntimeError(
                f"RLOF is unavailable in this OpenCV build (cv2 {cv2.__version__}). "
                "cv2.optflow.calcOpticalFlowSparseRLOF comes from the opencv_contrib "
                "optflow module. Install a build that ships it, or use "
                "SparseFlowAlgorithm.PYRAMIDAL_LUCAS_KANADE."
            )
        return cast(Callable[..., tuple[np.ndarray, np.ndarray, np.ndarray]], tracker)

    def __str__(self) -> str:
        """
        Compact single-line summary.

        Returns
        -------
        str
            Algorithm, window size and scale factor.
        """
        return (
            "SparseFlow("
            f"algorithm={self.parameters.algorithm.value}, "
            f"window_size={self.parameters.window_size}, "
            f"scale_factor={self.parameters.scale_factor})"
        )
