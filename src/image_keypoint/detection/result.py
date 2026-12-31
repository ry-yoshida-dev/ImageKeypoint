from __future__ import annotations

from dataclasses import dataclass

from array_type import BoolArray, Float32Array

from ..descriptor import DescriptorKind
from ..keypoint_array import KeypointArray
from ..read_only_array import ReadOnlyArray
from ..type_alias import DescriptorArray, MaskArray, Selector
from .method import DetectionMethod


@dataclass(frozen=True, eq=False)
class DetectionResult:
    """
    Keypoints and descriptors from one detector run.

    There is a single result type for every detector: corner detectors, blob detectors
    and full feature detectors all return this, with the columns they cannot measure
    left as ``nan`` inside :attr:`keypoints`. Callers never branch on the result type.

    Instances are immutable; every transformation returns a new result with keypoints
    and descriptor rows kept in step.

    Attributes
    ----------
    method : DetectionMethod
        Algorithm that produced this result.
    keypoints : KeypointArray
        Detected keypoints in input-image coordinates.
    descriptors : DescriptorArray | None
        Descriptor rows with shape ``(N, D)``, aligned with ``keypoints`` by row, or
        ``None`` when the detector computes no descriptors.
    image_shape : tuple[int, int] | None
        ``(height, width)`` of the image the coordinates lie in, as NumPy orders an image
        shape, or ``None`` when it is not known. Learned matchers need it, as they read
        positions relative to the image. Every detector of this package sets it.
    """

    method: DetectionMethod
    keypoints: KeypointArray
    descriptors: DescriptorArray | None
    image_shape: tuple[int, int] | None = None

    def __post_init__(self) -> None:
        if self.image_shape is not None and min(self.image_shape) <= 0:
            raise ValueError(f"image_shape must be positive, got {self.image_shape}")
        if self.descriptors is None:
            return
        if self.descriptors.ndim != 2:
            raise ValueError(f"descriptors must have shape (N, D), got {self.descriptors.shape}")
        if self.descriptors.shape[0] != self.keypoints.count:
            raise ValueError(
                "descriptors must have one row per keypoint: "
                f"{self.descriptors.shape[0]} rows for {self.keypoints.count} keypoints"
            )
        object.__setattr__(self, "descriptors", ReadOnlyArray.view(self.descriptors))

    @classmethod
    def empty(cls, method: DetectionMethod) -> DetectionResult:
        """
        Build a result holding no detections.

        Parameters
        ----------
        method : DetectionMethod
            Algorithm the empty result is attributed to.

        Returns
        -------
        DetectionResult
            Result with zero keypoints and no descriptors.
        """
        return cls(method=method, keypoints=KeypointArray.empty(), descriptors=None)

    @property
    def coordinates(self) -> Float32Array:
        """
        Keypoint positions.

        Returns
        -------
        Float32Array
            Array with shape ``(N, 2)`` holding ``(x, y)`` per row.
        """
        return self.keypoints.coordinates

    @property
    def descriptor_kind(self) -> DescriptorKind:
        """
        Descriptor family actually present in this result.

        This reflects the stored dtype rather than the method's native family, so a
        corner detector extended with BRIEF correctly reports ``BINARY``.

        Returns
        -------
        DescriptorKind
            ``NONE`` when there are no descriptors.
        """
        return DescriptorKind.of_descriptors(self.descriptors)

    @property
    def descriptor_dimension(self) -> int:
        """
        Length of one descriptor row.

        Returns
        -------
        int
            Column count of ``descriptors``, or ``0`` when there are none.
        """
        if self.descriptors is None:
            return 0
        return int(self.descriptors.shape[1])

    @property
    def is_empty(self) -> bool:
        """
        Whether the detector found nothing.

        Returns
        -------
        bool
            ``True`` when there are no keypoints.
        """
        return self.keypoints.is_empty

    def __len__(self) -> int:
        """
        Return the number of detected keypoints.

        Returns
        -------
        int
            Length of ``keypoints``.
        """
        return self.keypoints.count

    def select(self, selector: Selector) -> DetectionResult:
        """
        Take a subset of the detections.

        Parameters
        ----------
        selector : Selector
            Integer indices in any order, or a boolean mask of length ``N``.

        Returns
        -------
        DetectionResult
            Result holding the selected keypoints and their descriptor rows.
        """
        return DetectionResult(
            method=self.method,
            keypoints=self.keypoints.select(selector),
            descriptors=None if self.descriptors is None else self.descriptors[selector],
            image_shape=self.image_shape,
        )

    def scaled(self, factor: float) -> DetectionResult:
        """
        Multiply keypoint positions and sizes by a factor.

        Parameters
        ----------
        factor : float
            Multiplier applied to the geometry, ``image_shape`` included. Descriptors are
            unaffected.

        Returns
        -------
        DetectionResult
            Result with rescaled keypoints.

        Raises
        ------
        ValueError
            If ``factor`` is not positive.
        """
        if factor == 1.0:
            return self
        image_shape: tuple[int, int] | None = None
        if self.image_shape is not None:
            height, width = self.image_shape
            image_shape = (max(1, round(height * factor)), max(1, round(width * factor)))
        return DetectionResult(
            method=self.method,
            keypoints=self.keypoints.scaled(factor),
            descriptors=self.descriptors,
            image_shape=image_shape,
        )

    def filtered_by_mask(self, mask: MaskArray) -> DetectionResult:
        """
        Drop detections that fall outside an allowed region.

        Parameters
        ----------
        mask : MaskArray
            Mask with shape ``(H, W)`` in the same coordinates as the keypoints.
            Non-zero marks allowed pixels.

        Returns
        -------
        DetectionResult
            Result holding only the keypoints on allowed pixels.
        """
        return self.select(self.keypoints.within_mask(mask))

    def filtered(self, is_kept: BoolArray) -> DetectionResult:
        """
        Drop detections rejected by a caller-supplied mask.

        Parameters
        ----------
        is_kept : BoolArray
            Mask with shape ``(N,)``, ``True`` for the keypoints to keep.

        Returns
        -------
        DetectionResult
            Result holding the kept keypoints.

        Raises
        ------
        ValueError
            If the mask length differs from the keypoint count.
        """
        if is_kept.shape != (self.keypoints.count,):
            raise ValueError(
                f"is_kept must have shape ({self.keypoints.count},), got {is_kept.shape}"
            )
        return self.select(is_kept)

    def top_by_response(self, count: int) -> DetectionResult:
        """
        Keep the strongest detections.

        Parameters
        ----------
        count : int
            Number of keypoints to keep.

        Returns
        -------
        DetectionResult
            Result of at most ``count`` keypoints, ordered by descending response.

        Raises
        ------
        ValueError
            If ``count`` is negative.
        """
        if count < 0:
            raise ValueError(f"count must not be negative, got {count}")
        if count >= self.keypoints.count:
            return self
        return self.select(self.keypoints.strongest_indices(count))

    def __str__(self) -> str:
        """
        Compact single-line summary.

        Returns
        -------
        str
            Method, keypoint count and descriptor shape.
        """
        if self.descriptors is None:
            descriptor_summary = "descriptors=None"
        else:
            descriptor_summary = (
                f"descriptors={self.descriptors.shape} {self.descriptor_kind.value}"
            )
        return (
            f"DetectionResult(method={self.method.value}, "
            f"keypoints={self.keypoints.count}, {descriptor_summary})"
        )
