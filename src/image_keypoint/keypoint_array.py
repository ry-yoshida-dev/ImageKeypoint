from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import numpy as np
from array_type import BoolArray, Float32Array, IndexArray, Int32Array

from .keypoint import UNKNOWN_ATTRIBUTE, UNKNOWN_INDEX, Keypoint
from .read_only_view import read_only_view
from .type_alias import MaskArray, Selector

STRUCTURED_DTYPE = np.dtype(
    [
        ("x", np.float32),
        ("y", np.float32),
        ("size", np.float32),
        ("angle", np.float32),
        ("response", np.float32),
        ("octave", np.int32),
        ("class_id", np.int32),
    ]
)


@dataclass(frozen=True, eq=False)
class KeypointArray:
    """
    A batch of keypoints held as parallel NumPy arrays.

    Every attribute is a column of length ``N`` aligned by row index, so attribute
    access is a view rather than a per-keypoint conversion, and every derived quantity
    is a vectorised expression. Instances are immutable: the transformation methods all
    return a new array.

    Unknown scalar attributes are ``nan`` and unknown indices are ``-1``. A detector
    that reports no orientation leaves ``angles`` filled with ``nan``, which keeps the
    absence visible through any later arithmetic.

    Construct instances with :meth:`from_coordinates`, :meth:`empty` or
    :meth:`from_structured_array` rather than passing columns directly.

    Attributes
    ----------
    coordinates : Float32Array
        Positions with shape ``(N, 2)``, holding ``(x, y)`` per row.
    sizes : Float32Array
        Feature diameters in pixels with shape ``(N,)``.
    angles : Float32Array
        Orientations in degrees with shape ``(N,)``.
    responses : Float32Array
        Detector strengths with shape ``(N,)``.
    octaves : Int32Array
        Pyramid levels with shape ``(N,)``.
    class_ids : Int32Array
        Caller-defined grouping labels with shape ``(N,)``.
    """

    coordinates: Float32Array
    sizes: Float32Array
    angles: Float32Array
    responses: Float32Array
    octaves: Int32Array
    class_ids: Int32Array

    def __post_init__(self) -> None:
        coordinates = np.ascontiguousarray(self.coordinates, dtype=np.float32)
        if coordinates.ndim != 2 or coordinates.shape[1] != 2:
            raise ValueError(f"coordinates must have shape (N, 2), got {tuple(coordinates.shape)}")
        count = int(coordinates.shape[0])
        object.__setattr__(self, "coordinates", read_only_view(coordinates))
        object.__setattr__(self, "sizes", self._as_float_column(self.sizes, count, "sizes"))
        object.__setattr__(self, "angles", self._as_float_column(self.angles, count, "angles"))
        object.__setattr__(
            self, "responses", self._as_float_column(self.responses, count, "responses")
        )
        object.__setattr__(self, "octaves", self._as_int_column(self.octaves, count, "octaves"))
        object.__setattr__(
            self, "class_ids", self._as_int_column(self.class_ids, count, "class_ids")
        )

    @classmethod
    def from_coordinates(
        cls,
        coordinates: np.ndarray,
        *,
        sizes: np.ndarray | None = None,
        angles: np.ndarray | None = None,
        responses: np.ndarray | None = None,
        octaves: np.ndarray | None = None,
        class_ids: np.ndarray | None = None,
    ) -> KeypointArray:
        """
        Build an array from positions plus any attributes the detector provides.

        Parameters
        ----------
        coordinates : np.ndarray
            Positions with shape ``(N, 2)`` or ``(N, 1, 2)``. OpenCV corner detectors
            return the latter, which is flattened here.
        sizes : np.ndarray | None
            Feature diameters with shape ``(N,)``. Filled with ``nan`` when omitted.
        angles : np.ndarray | None
            Orientations in degrees with shape ``(N,)``. Filled with ``nan`` when omitted.
        responses : np.ndarray | None
            Detector strengths with shape ``(N,)``. Filled with ``nan`` when omitted.
        octaves : np.ndarray | None
            Pyramid levels with shape ``(N,)``. Filled with ``-1`` when omitted.
        class_ids : np.ndarray | None
            Grouping labels with shape ``(N,)``. Filled with ``-1`` when omitted.

        Returns
        -------
        KeypointArray
            Array of ``N`` keypoints with every column normalised and length-checked.

        Raises
        ------
        ValueError
            If ``coordinates`` cannot be read as ``(N, 2)`` positions, or if a supplied
            column length disagrees with ``N``.
        """
        positions = np.ascontiguousarray(coordinates, dtype=np.float32)
        if positions.size == 0:
            positions = positions.reshape(0, 2)
        elif positions.ndim == 3 and positions.shape[1] == 1 and positions.shape[2] == 2:
            positions = positions.reshape(-1, 2)
        elif positions.ndim != 2 or positions.shape[1] != 2:
            raise ValueError(
                f"coordinates must have shape (N, 2) or (N, 1, 2), got {tuple(positions.shape)}"
            )
        count = int(positions.shape[0])
        return cls(
            coordinates=positions,
            sizes=cls._column_or_fill(sizes, count, UNKNOWN_ATTRIBUTE, np.float32),
            angles=cls._column_or_fill(angles, count, UNKNOWN_ATTRIBUTE, np.float32),
            responses=cls._column_or_fill(responses, count, UNKNOWN_ATTRIBUTE, np.float32),
            octaves=cls._column_or_fill(octaves, count, UNKNOWN_INDEX, np.int32),
            class_ids=cls._column_or_fill(class_ids, count, UNKNOWN_INDEX, np.int32),
        )

    @classmethod
    def empty(cls) -> KeypointArray:
        """
        Build an array holding no keypoints.

        Returns
        -------
        KeypointArray
            Array of length zero with correctly shaped and typed columns.
        """
        return cls.from_coordinates(np.empty((0, 2), dtype=np.float32))

    @classmethod
    def concatenate(cls, arrays: Sequence[KeypointArray]) -> KeypointArray:
        """
        Join several arrays end to end.

        Parameters
        ----------
        arrays : Sequence[KeypointArray]
            Arrays to join, in order.

        Returns
        -------
        KeypointArray
            Array whose length is the sum of the input lengths.
        """
        if len(arrays) == 0:
            return cls.empty()
        return cls(
            coordinates=np.concatenate([array.coordinates for array in arrays], axis=0),
            sizes=np.concatenate([array.sizes for array in arrays]),
            angles=np.concatenate([array.angles for array in arrays]),
            responses=np.concatenate([array.responses for array in arrays]),
            octaves=np.concatenate([array.octaves for array in arrays]),
            class_ids=np.concatenate([array.class_ids for array in arrays]),
        )

    @classmethod
    def from_structured_array(cls, records: np.ndarray) -> KeypointArray:
        """
        Rebuild an array from the structured form produced by :meth:`to_structured_array`.

        Parameters
        ----------
        records : np.ndarray
            Structured array whose dtype matches ``STRUCTURED_DTYPE``.

        Returns
        -------
        KeypointArray
            Array holding the same keypoints as ``records``.

        Raises
        ------
        ValueError
            If the dtype does not match ``STRUCTURED_DTYPE``.
        """
        if records.dtype != STRUCTURED_DTYPE:
            raise ValueError(f"records dtype must be {STRUCTURED_DTYPE}, got {records.dtype}")
        return cls.from_coordinates(
            np.stack([records["x"], records["y"]], axis=-1),
            sizes=records["size"],
            angles=records["angle"],
            responses=records["response"],
            octaves=records["octave"],
            class_ids=records["class_id"],
        )

    @property
    def x(self) -> Float32Array:
        """
        Horizontal positions.

        Returns
        -------
        Float32Array
            Column view with shape ``(N,)``.
        """
        return self.coordinates[:, 0]

    @property
    def y(self) -> Float32Array:
        """
        Vertical positions.

        Returns
        -------
        Float32Array
            Column view with shape ``(N,)``.
        """
        return self.coordinates[:, 1]

    @property
    def count(self) -> int:
        """
        Return the number of keypoints.

        Returns
        -------
        int
            Length of every column.
        """
        return int(self.coordinates.shape[0])

    @property
    def is_empty(self) -> bool:
        """
        Whether the array holds no keypoints.

        Returns
        -------
        bool
            ``True`` when :attr:`count` is zero.
        """
        return self.count == 0

    @property
    def is_size_available(self) -> bool:
        """
        Whether any keypoint carries a scale measurement.

        Returns
        -------
        bool
            ``True`` when at least one entry of ``sizes`` is not ``nan``.
        """
        return bool(np.any(~np.isnan(self.sizes)))

    @property
    def is_angle_available(self) -> bool:
        """
        Whether any keypoint carries an orientation measurement.

        Returns
        -------
        bool
            ``True`` when at least one entry of ``angles`` is not ``nan``.
        """
        return bool(np.any(~np.isnan(self.angles)))

    @property
    def is_response_available(self) -> bool:
        """
        Whether any keypoint carries a detector strength.

        Returns
        -------
        bool
            ``True`` when at least one entry of ``responses`` is not ``nan``.
        """
        return bool(np.any(~np.isnan(self.responses)))

    def __len__(self) -> int:
        """
        Return the number of keypoints.

        Returns
        -------
        int
            Same value as :attr:`count`.
        """
        return self.count

    def __getitem__(self, index: int) -> Keypoint:
        """
        Read one keypoint as a scalar record.

        Use :meth:`select` to take a subset without leaving array form.

        Parameters
        ----------
        index : int
            Row index, negative values counting from the end.

        Returns
        -------
        Keypoint
            The keypoint at ``index``.
        """
        return Keypoint(
            x=float(self.coordinates[index, 0]),
            y=float(self.coordinates[index, 1]),
            size=float(self.sizes[index]),
            angle=float(self.angles[index]),
            response=float(self.responses[index]),
            octave=int(self.octaves[index]),
            class_id=int(self.class_ids[index]),
        )

    def __iter__(self) -> Iterator[Keypoint]:
        """
        Walk the keypoints one record at a time.

        Prefer the column properties for anything that can be expressed as an array
        operation; this exists for interoperability, not for bulk work.

        Returns
        -------
        Iterator[Keypoint]
            Records in row order.
        """
        for index in range(self.count):
            yield self[index]

    def select(self, selector: Selector) -> KeypointArray:
        """
        Take a subset of the keypoints.

        Parameters
        ----------
        selector : Selector
            Integer indices in any order, or a boolean mask of length ``N``.

        Returns
        -------
        KeypointArray
            Array holding the selected rows, in the order given by ``selector``.
        """
        return KeypointArray(
            coordinates=self.coordinates[selector],
            sizes=self.sizes[selector],
            angles=self.angles[selector],
            responses=self.responses[selector],
            octaves=self.octaves[selector],
            class_ids=self.class_ids[selector],
        )

    def scaled(self, factor: float) -> KeypointArray:
        """
        Multiply positions and feature sizes by a factor.

        Parameters
        ----------
        factor : float
            Multiplier applied to ``coordinates`` and ``sizes``. Pass
            ``ImageScaler.inverse_scale_factor`` to map detections from a downscaled
            working image back to the input resolution.

        Returns
        -------
        KeypointArray
            Array with rescaled geometry. ``self`` is returned when ``factor`` is ``1.0``.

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
        return KeypointArray(
            coordinates=self.coordinates * scale,
            sizes=self.sizes * scale,
            angles=self.angles,
            responses=self.responses,
            octaves=self.octaves,
            class_ids=self.class_ids,
        )

    def translated(self, offset_x: float, offset_y: float) -> KeypointArray:
        """
        Shift every position by a fixed offset.

        Parameters
        ----------
        offset_x : float
            Pixels added to every ``x``.
        offset_y : float
            Pixels added to every ``y``.

        Returns
        -------
        KeypointArray
            Array with shifted positions and unchanged attributes.
        """
        offset = np.array([offset_x, offset_y], dtype=np.float32)
        return KeypointArray(
            coordinates=self.coordinates + offset,
            sizes=self.sizes,
            angles=self.angles,
            responses=self.responses,
            octaves=self.octaves,
            class_ids=self.class_ids,
        )

    def within_mask(self, mask: MaskArray) -> BoolArray:
        """
        Test which keypoints fall on an allowed pixel.

        Positions are rounded to the nearest pixel. Keypoints outside the mask bounds
        are reported as excluded.

        Parameters
        ----------
        mask : MaskArray
            Mask with shape ``(H, W)``. Non-zero marks allowed pixels.

        Returns
        -------
        BoolArray
            Mask with shape ``(N,)``, ``True`` where the keypoint is allowed.

        Raises
        ------
        ValueError
            If ``mask`` is not 2-D.
        """
        if mask.ndim != 2:
            raise ValueError(f"mask must have shape (H, W), got {mask.shape}")
        height, width = mask.shape
        is_allowed = np.zeros(self.count, dtype=np.bool_)
        if self.is_empty:
            return is_allowed
        columns = np.rint(self.x).astype(np.intp)
        rows = np.rint(self.y).astype(np.intp)
        is_inside = (columns >= 0) & (columns < width) & (rows >= 0) & (rows < height)
        is_allowed[is_inside] = mask[rows[is_inside], columns[is_inside]] != 0
        return is_allowed

    def inside_bounds(self, height: int, width: int) -> BoolArray:
        """
        Test which keypoints fall inside an image rectangle.

        Parameters
        ----------
        height : int
            Image height in pixels.
        width : int
            Image width in pixels.

        Returns
        -------
        BoolArray
            Mask with shape ``(N,)``, ``True`` where ``0 <= x < width`` and
            ``0 <= y < height``.
        """
        return (
            (self.x >= 0.0) & (self.x < float(width)) & (self.y >= 0.0) & (self.y < float(height))
        )

    def sorted_by_response(self) -> KeypointArray:
        """
        Order the keypoints from strongest to weakest.

        Keypoints with an unknown response sort last.

        Returns
        -------
        KeypointArray
            Array ordered by descending ``responses``.
        """
        return self.select(self.response_order())

    def top_by_response(self, count: int) -> KeypointArray:
        """
        Keep the strongest keypoints.

        Parameters
        ----------
        count : int
            Number of keypoints to keep. Values at or above :attr:`count` return the
            array unchanged.

        Returns
        -------
        KeypointArray
            Array of at most ``count`` keypoints, ordered by descending ``responses``.

        Raises
        ------
        ValueError
            If ``count`` is negative.
        """
        if count < 0:
            raise ValueError(f"count must not be negative, got {count}")
        if count >= self.count:
            return self
        return self.select(self.strongest_indices(count))

    def to_structured_array(self) -> np.ndarray:
        """
        Pack every column into one structured array.

        The result is a single self-describing block suitable for ``np.save``.

        Returns
        -------
        np.ndarray
            Structured array of length ``N`` with dtype ``STRUCTURED_DTYPE``.
        """
        records = np.empty(self.count, dtype=STRUCTURED_DTYPE)
        records["x"] = self.x
        records["y"] = self.y
        records["size"] = self.sizes
        records["angle"] = self.angles
        records["response"] = self.responses
        records["octave"] = self.octaves
        records["class_id"] = self.class_ids
        return records

    def __str__(self) -> str:
        """
        Compact single-line summary.

        Returns
        -------
        str
            Keypoint count and which optional columns carry measurements.
        """
        available = [
            name
            for name, is_available in (
                ("size", self.is_size_available),
                ("angle", self.is_angle_available),
                ("response", self.is_response_available),
            )
            if is_available
        ]
        attributes = ", ".join(available) if available else "none"
        return f"KeypointArray(count={self.count}, measured={attributes})"

    def response_order(self) -> IndexArray:
        """
        Row order that sorts by descending response, with unknown responses last.

        Use this to reorder a keypoint array together with data held alongside it, such
        as descriptor rows.

        Returns
        -------
        IndexArray
            Permutation of ``range(N)``.
        """
        return np.argsort(-self._ranking_scores(), kind="stable")

    def strongest_indices(self, count: int, is_kept: BoolArray | None = None) -> IndexArray:
        """
        Rows of the strongest keypoints, optionally restricted to a subset.

        Only the requested rows are ordered, so the cost is linear in ``N`` plus a sort
        of ``count`` entries rather than a full sort. Taking a subset and a cap together
        is what lets a detector apply its mask and its keypoint cap in one gather.

        Responses are negated and ranked upwards, so an unknown response — already
        ``-inf`` — sorts last.

        A subset is taken by ranking only the rows it holds, not by penalising the rows
        it excludes. An excluded row and a kept row whose response is unknown would
        otherwise both rank at positive infinity, and a tie between the two could return
        the excluded one.

        Parameters
        ----------
        count : int
            Number of rows to return. The result is shorter when fewer rows qualify.
        is_kept : BoolArray | None
            Optional mask with shape ``(N,)`` restricting which rows may be returned.
            ``None`` considers every row.

        Returns
        -------
        IndexArray
            At most ``count`` row indices, ordered by descending response with unknown
            responses last and ties broken towards the lower row index.

        Raises
        ------
        ValueError
            If ``count`` is negative, or if ``is_kept`` has the wrong length.
        """
        if count < 0:
            raise ValueError(f"count must not be negative, got {count}")
        penalties = -self._ranking_scores()
        if is_kept is None:
            return self._smallest_indices(penalties, count)
        if is_kept.shape != (self.count,):
            raise ValueError(f"is_kept must have shape ({self.count},), got {is_kept.shape}")
        candidates: IndexArray = np.flatnonzero(is_kept)
        return candidates[self._smallest_indices(penalties[candidates], count)]

    @staticmethod
    def _smallest_indices(values: Float32Array, count: int) -> IndexArray:
        """
        Rows of the smallest values, without ordering the rest of the column.

        The cut can fall inside a run of equal values, and a stable order keeps the lowest
        rows of that run, so rows below the cut-off and rows on it are taken separately.

        Parameters
        ----------
        values : Float32Array
            Column to rank, with shape ``(N,)`` and no ``nan``.
        count : int
            Number of rows to return, not negative.

        Returns
        -------
        IndexArray
            Identical to ``np.argsort(values, kind="stable")[:count]``.
        """
        if count == 0:
            return np.empty(0, dtype=np.intp)
        if count >= values.shape[0]:
            return np.argsort(values, kind="stable")
        cutoff = np.partition(values, count - 1)[count - 1]
        below: IndexArray = np.flatnonzero(values < cutoff)
        tied: IndexArray = np.flatnonzero(values == cutoff)
        ordered_below: IndexArray = below[np.argsort(values[below], kind="stable")]
        return np.concatenate((ordered_below, tied[: count - below.shape[0]]))

    def _ranking_scores(self) -> Float32Array:
        """
        Responses with unknown values replaced by negative infinity.

        Returns
        -------
        Float32Array
            Array with shape ``(N,)`` safe to sort in descending order.
        """
        return np.where(np.isnan(self.responses), -np.inf, self.responses)

    @staticmethod
    def _as_float_column(values: np.ndarray, count: int, name: str) -> Float32Array:
        """
        Normalise a float column to ``float32`` of length ``count``.

        Parameters
        ----------
        values : np.ndarray
            Candidate column.
        count : int
            Required length.
        name : str
            Field name used in the error message.

        Returns
        -------
        Float32Array
            Contiguous ``float32`` array with shape ``(count,)``.

        Raises
        ------
        ValueError
            If the column length differs from ``count``.
        """
        column = np.ascontiguousarray(values, dtype=np.float32).reshape(-1)
        if column.shape[0] != count:
            raise ValueError(f"{name} must have length {count}, got {column.shape[0]}")
        return read_only_view(column)

    @staticmethod
    def _as_int_column(values: np.ndarray, count: int, name: str) -> Int32Array:
        """
        Normalise an integer column to ``int32`` of length ``count``.

        Parameters
        ----------
        values : np.ndarray
            Candidate column.
        count : int
            Required length.
        name : str
            Field name used in the error message.

        Returns
        -------
        Int32Array
            Contiguous ``int32`` array with shape ``(count,)``.

        Raises
        ------
        ValueError
            If the column length differs from ``count``.
        """
        column = np.ascontiguousarray(values, dtype=np.int32).reshape(-1)
        if column.shape[0] != count:
            raise ValueError(f"{name} must have length {count}, got {column.shape[0]}")
        return read_only_view(column)

    @staticmethod
    def _column_or_fill(
        values: np.ndarray | None,
        count: int,
        fill_value: float,
        dtype: type[np.float32 | np.int32],
    ) -> np.ndarray:
        """
        Return a supplied column, or a constant column when it is absent.

        Parameters
        ----------
        values : np.ndarray | None
            Candidate column, or ``None`` to fill.
        count : int
            Required length.
        fill_value : float
            Value used when ``values`` is ``None``.
        dtype : type[np.float32 | np.int32]
            Storage dtype of the column.

        Returns
        -------
        np.ndarray
            Column with shape ``(count,)`` and dtype ``dtype``.
        """
        if values is None:
            return np.full(count, fill_value, dtype=dtype)
        return np.ascontiguousarray(values, dtype=dtype).reshape(-1)
