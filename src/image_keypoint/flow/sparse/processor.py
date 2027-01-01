from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import cast

import cv2
import numpy as np
from array_type import Float32Array
from image_tools import ChannelConverter

from ...detection import KeypointDetector
from ...type_alias import ImageArray, MaskArray
from ..processor import FlowProcessor
from .algorithm import SparseFlowAlgorithm
from .parameter import SparseFlowParameters
from .result import SparseFlowResult
from .tracker_output import TrackerOutput


@dataclass(repr=False, eq=False)
class SparseFlowProcessor(FlowProcessor[SparseFlowParameters]):
    """
    Sparse keypoint tracking between two frames.

    Keypoints to track come from the seed detector by default, but :meth:`run` also accepts
    them directly, so a caller can track their own points, reuse the previous frame's
    tracked positions, or seed from any detector in this package. The mask constrains
    detection only and is ignored when keypoints are supplied.

    Attributes
    ----------
    parameters : SparseFlowParameters
        Configuration of the tracker.
    detector : KeypointDetector | None
        Detector used to seed keypoints when none are supplied, such as a caller's own
        implementation. ``None`` builds the one ``parameters.detection`` names.
    """

    parameters: SparseFlowParameters
    detector: KeypointDetector | None = None
    _seed_detector: KeypointDetector = field(init=False)

    def __post_init__(self) -> None:
        self._seed_detector = (
            self.parameters.detection.build_detector() if self.detector is None else self.detector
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

        The frames are validated first but scaled and converted only once there is
        something to track, so a frame pair that yields no keypoints costs no resize.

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
        self.validate(source_image, target_image, mask)
        origin_coordinates = self._resolve_source_coordinates(
            source_image,
            mask,
            source_coordinates,
        )
        if origin_coordinates.shape[0] == 0:
            return SparseFlowResult.empty()

        frames = self.prepare(source_image, target_image, mask)
        scale_factor = self.parameters.scale_factor
        tracked = self._track(
            frames.source,
            frames.target,
            origin_coordinates * np.float32(scale_factor),
        )
        return tracked.scaled(1.0 / scale_factor)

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
            return self._seed_detector.detect(source_image, mask).keypoints.coordinates
        block = np.ascontiguousarray(source_coordinates, dtype=np.float32)
        if block.size == 0:
            return block.reshape(0, 2)
        if block.ndim != 2 or block.shape[1] != 2:
            raise ValueError(f"source_coordinates must have shape (N, 2), got {block.shape}")
        return block

    def _track(
        self,
        source_image: ImageArray,
        target_image: ImageArray,
        source_coordinates: Float32Array,
    ) -> SparseFlowResult:
        """
        Run the configured tracker on scaled frames.

        The frames arrive in their input channel layout and each algorithm converts
        them itself, because RLOF needs two layouts of the same frame: colour for the
        tracker and grayscale for the estimate seeding it. Converting once per layout
        from the scaled frame keeps a grayscale input from being expanded to colour and
        immediately reduced back.

        Parameters
        ----------
        source_image : ImageArray
            First frame at working resolution, in its input channel layout.
        target_image : ImageArray
            Second frame at working resolution, in its input channel layout.
        source_coordinates : Float32Array
            Keypoints with shape ``(N, 2)`` in working-frame coordinates.

        Returns
        -------
        SparseFlowResult
            Tracking outcome in working-frame coordinates.
        """
        tracking_points = np.ascontiguousarray(
            source_coordinates.reshape(-1, 1, 2), dtype=np.float32
        )
        match self.parameters.algorithm:
            case SparseFlowAlgorithm.PYRAMIDAL_LUCAS_KANADE:
                output = self._run_lucas_kanade(
                    ChannelConverter.to_grayscale(source_image),
                    ChannelConverter.to_grayscale(target_image),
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
            target_coordinates=np.ascontiguousarray(target_points, dtype=np.float32),
            status=np.ascontiguousarray(status, dtype=np.uint8),
            errors=np.ascontiguousarray(errors, dtype=np.float32),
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
        Lucas-Kanade on the luminance of the same frames provides the initial positions.
        Both layouts are derived from the scaled frame rather than from each other, so a
        grayscale input is never expanded to colour only to be reduced back.

        Parameters
        ----------
        source_image : ImageArray
            First frame at working resolution, in its input channel layout.
        target_image : ImageArray
            Second frame at working resolution, in its input channel layout.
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
            ChannelConverter.to_grayscale(source_image),
            ChannelConverter.to_grayscale(target_image),
            tracking_points,
        )
        target_points, status, errors = tracker(
            ChannelConverter.to_bgr(source_image),
            ChannelConverter.to_bgr(target_image),
            tracking_points,
            initial.target_coordinates.copy(),
        )
        return TrackerOutput(
            target_coordinates=np.ascontiguousarray(target_points, dtype=np.float32),
            status=np.ascontiguousarray(status, dtype=np.uint8),
            errors=np.ascontiguousarray(errors, dtype=np.float32),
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
            "SparseFlowProcessor("
            f"algorithm={self.parameters.algorithm.value}, "
            f"window_size={self.parameters.window_size}, "
            f"scale_factor={self.parameters.scale_factor})"
        )
