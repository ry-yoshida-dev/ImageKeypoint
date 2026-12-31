from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import BoolArray, Float32Array

from ...read_only_array import ReadOnlyArray
from ...type_alias import Selector

EMPTY_STATISTIC = np.nan


@dataclass(frozen=True, eq=False)
class SparseFlowResult:
    """
    Per-keypoint tracking from one frame to the next.

    Row ``i`` states that ``source_coordinates[i]`` was tracked to
    ``target_coordinates[i]``, that the tracker succeeded when ``is_tracked[i]`` holds,
    and that it reported ``errors[i]`` doing so. Every row of the input keypoints is
    kept, including the failures, so the result stays aligned with whatever produced
    those keypoints.

    Coordinates use shape ``(N, 2)`` throughout. The ``(N, 1, 2)`` layout OpenCV wants
    is confined to the processor, and the boolean ``is_tracked`` replaces OpenCV's
    ``(N, 1)`` ``uint8`` status.

    The summary statistics are computed over the tracked rows only and are ``nan`` when
    nothing was tracked. Nothing is fabricated to fill an empty result.

    Attributes
    ----------
    source_coordinates : Float32Array
        Positions in the first frame, with shape ``(N, 2)``.
    target_coordinates : Float32Array
        Positions in the second frame, with shape ``(N, 2)``. Rows where
        ``is_tracked`` is ``False`` hold whatever the tracker left behind and should not
        be read.
    is_tracked : BoolArray
        Mask with shape ``(N,)``, ``True`` where tracking succeeded.
    errors : Float32Array
        Tracking error per row, with shape ``(N,)``. Lower is better.
    """

    source_coordinates: Float32Array
    target_coordinates: Float32Array
    is_tracked: BoolArray
    errors: Float32Array

    def __post_init__(self) -> None:
        source = self._as_coordinates(self.source_coordinates, "source_coordinates")
        target = self._as_coordinates(self.target_coordinates, "target_coordinates")
        is_tracked = np.ascontiguousarray(self.is_tracked, dtype=np.bool_).reshape(-1)
        errors = np.ascontiguousarray(self.errors, dtype=np.float32).reshape(-1)
        count = source.shape[0]
        if target.shape[0] != count:
            raise ValueError(
                "source_coordinates and target_coordinates must have the same length, "
                f"got {count} and {target.shape[0]}"
            )
        if is_tracked.shape[0] != count:
            raise ValueError(f"is_tracked must have length {count}, got {is_tracked.shape[0]}")
        if errors.shape[0] != count:
            raise ValueError(f"errors must have length {count}, got {errors.shape[0]}")
        object.__setattr__(self, "source_coordinates", ReadOnlyArray.view(source))
        object.__setattr__(self, "target_coordinates", ReadOnlyArray.view(target))
        object.__setattr__(self, "is_tracked", ReadOnlyArray.view(is_tracked))
        object.__setattr__(self, "errors", ReadOnlyArray.view(errors))

    @classmethod
    def empty(cls) -> SparseFlowResult:
        """
        Build a result holding no keypoints.

        Returns
        -------
        SparseFlowResult
            Result of length zero with correctly shaped and typed columns.
        """
        return cls(
            source_coordinates=np.empty((0, 2), dtype=np.float32),
            target_coordinates=np.empty((0, 2), dtype=np.float32),
            is_tracked=np.empty(0, dtype=np.bool_),
            errors=np.empty(0, dtype=np.float32),
        )

    @property
    def count(self) -> int:
        """
        Return the number of keypoints the tracker was given.

        Returns
        -------
        int
            Row count, successes and failures together.
        """
        return int(self.source_coordinates.shape[0])

    @property
    def tracked_count(self) -> int:
        """
        Return the number of keypoints that were tracked successfully.

        Returns
        -------
        int
            Count of ``True`` entries in ``is_tracked``.
        """
        return int(np.count_nonzero(self.is_tracked))

    @property
    def tracked_ratio(self) -> float:
        """
        Fraction of keypoints that were tracked successfully.

        Returns
        -------
        float
            Value in ``[0, 1]``, or ``nan`` when there were no keypoints.
        """
        if self.count == 0:
            return EMPTY_STATISTIC
        return self.tracked_count / self.count

    @property
    def displacements(self) -> Float32Array:
        """
        Vector from each source position to its target position.

        Rows where tracking failed are included; filter with :meth:`tracked` first when
        that matters.

        Returns
        -------
        Float32Array
            Array with shape ``(N, 2)`` holding ``(dx, dy)`` per row.
        """
        return self.target_coordinates - self.source_coordinates

    @property
    def magnitudes(self) -> Float32Array:
        """
        Length of each displacement.

        Returns
        -------
        Float32Array
            Array with shape ``(N,)``.
        """
        displacements = self.displacements
        return np.hypot(displacements[:, 0], displacements[:, 1])

    @property
    def mean_displacement(self) -> Float32Array:
        """
        Average displacement of the tracked keypoints.

        Returns
        -------
        Float32Array
            Array with shape ``(2,)``, filled with ``nan`` when nothing was tracked.
        """
        if self.tracked_count == 0:
            return np.full(2, EMPTY_STATISTIC, dtype=np.float32)
        return np.mean(self.displacements[self.is_tracked], axis=0)

    @property
    def median_displacement(self) -> Float32Array:
        """
        Component-wise median displacement of the tracked keypoints.

        The median resists the occasional badly tracked keypoint that survives the
        status flag, which makes it the better choice for estimating global motion.

        Returns
        -------
        Float32Array
            Array with shape ``(2,)``, filled with ``nan`` when nothing was tracked.
        """
        if self.tracked_count == 0:
            return np.full(2, EMPTY_STATISTIC, dtype=np.float32)
        return np.median(self.displacements[self.is_tracked], axis=0)

    @property
    def displacement_deviation(self) -> Float32Array:
        """
        Component-wise standard deviation of the tracked displacements.

        Returns
        -------
        Float32Array
            Array with shape ``(2,)``, filled with ``nan`` when nothing was tracked.
        """
        if self.tracked_count == 0:
            return np.full(2, EMPTY_STATISTIC, dtype=np.float32)
        return np.std(self.displacements[self.is_tracked], axis=0)

    @property
    def mean_magnitude(self) -> float:
        """
        Average displacement length over the tracked keypoints.

        Returns
        -------
        float
            Mean length, or ``nan`` when nothing was tracked.
        """
        if self.tracked_count == 0:
            return EMPTY_STATISTIC
        return float(np.mean(self.magnitudes[self.is_tracked]))

    def __len__(self) -> int:
        """
        Return the number of keypoints the tracker was given.

        Returns
        -------
        int
            Same value as :attr:`count`.
        """
        return self.count

    def select(self, selector: Selector) -> SparseFlowResult:
        """
        Take a subset of the rows.

        Parameters
        ----------
        selector : Selector
            Integer indices in any order, or a boolean mask of length ``N``.

        Returns
        -------
        SparseFlowResult
            Result holding the selected rows.
        """
        return SparseFlowResult(
            source_coordinates=self.source_coordinates[selector],
            target_coordinates=self.target_coordinates[selector],
            is_tracked=self.is_tracked[selector],
            errors=self.errors[selector],
        )

    def tracked(self) -> SparseFlowResult:
        """
        Drop the keypoints the tracker failed on.

        Returns
        -------
        SparseFlowResult
            Result in which every row was tracked successfully.
        """
        return self.select(self.is_tracked)

    def filtered_by_error(self, max_error: float) -> SparseFlowResult:
        """
        Mark keypoints whose tracking error is too high as untracked.

        The rows are kept so that the result stays aligned with the keypoints it was
        built from; only ``is_tracked`` changes.

        Parameters
        ----------
        max_error : float
            Largest error to accept, inclusive.

        Returns
        -------
        SparseFlowResult
            Result with the same rows and a tightened ``is_tracked``.
        """
        return SparseFlowResult(
            source_coordinates=self.source_coordinates,
            target_coordinates=self.target_coordinates,
            is_tracked=self.is_tracked & (self.errors <= np.float32(max_error)),
            errors=self.errors,
        )

    def filtered_by_bounds(self, height: int, width: int) -> SparseFlowResult:
        """
        Mark keypoints tracked outside the frame as untracked.

        Parameters
        ----------
        height : int
            Frame height in pixels.
        width : int
            Frame width in pixels.

        Returns
        -------
        SparseFlowResult
            Result with the same rows and a tightened ``is_tracked``.
        """
        target_x = self.target_coordinates[:, 0]
        target_y = self.target_coordinates[:, 1]
        is_inside: BoolArray = (
            (target_x >= 0.0)
            & (target_x < float(width))
            & (target_y >= 0.0)
            & (target_y < float(height))
        )
        return SparseFlowResult(
            source_coordinates=self.source_coordinates,
            target_coordinates=self.target_coordinates,
            is_tracked=self.is_tracked & is_inside,
            errors=self.errors,
        )

    def scaled(self, factor: float) -> SparseFlowResult:
        """
        Multiply every position by a factor.

        Parameters
        ----------
        factor : float
            Multiplier applied to both coordinate blocks. Pass
            ``ImageScaler.inverse_scale_factor`` to map a result computed on downscaled
            frames back to the input resolution.

        Returns
        -------
        SparseFlowResult
            Result with rescaled positions. ``self`` is returned when ``factor`` is
            ``1.0``.

        Raises
        ------
        ValueError
            If ``factor`` is not positive.
        """
        if factor <= 0.0:
            raise ValueError(f"factor must be positive, got {factor}")
        if factor == 1.0:
            return self
        scale = np.float32(factor)
        return SparseFlowResult(
            source_coordinates=self.source_coordinates * scale,
            target_coordinates=self.target_coordinates * scale,
            is_tracked=self.is_tracked,
            errors=self.errors,
        )

    def __str__(self) -> str:
        """
        Compact single-line summary.

        Returns
        -------
        str
            Tracked count out of the total, and the mean tracked displacement length.
        """
        if self.tracked_count == 0:
            return f"SparseFlowResult(tracked=0/{self.count})"
        return (
            f"SparseFlowResult(tracked={self.tracked_count}/{self.count}, "
            f"mean_magnitude={self.mean_magnitude:.3f})"
        )

    @staticmethod
    def _as_coordinates(values: np.ndarray, name: str) -> Float32Array:
        """
        Normalise a coordinate block to ``float32`` with shape ``(N, 2)``.

        Parameters
        ----------
        values : np.ndarray
            Candidate block with shape ``(N, 2)`` or ``(N, 1, 2)``.
        name : str
            Field name used in the error message.

        Returns
        -------
        Float32Array
            Contiguous ``float32`` array with shape ``(N, 2)``.

        Raises
        ------
        ValueError
            If the block cannot be read as ``(N, 2)`` positions.
        """
        block = np.ascontiguousarray(values, dtype=np.float32)
        if block.size == 0:
            return block.reshape(0, 2)
        if block.ndim == 3 and block.shape[1] == 1 and block.shape[2] == 2:
            return block.reshape(-1, 2)
        if block.ndim != 2 or block.shape[1] != 2:
            raise ValueError(f"{name} must have shape (N, 2) or (N, 1, 2), got {block.shape}")
        return block
