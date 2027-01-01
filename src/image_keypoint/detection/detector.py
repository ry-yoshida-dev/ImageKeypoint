from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, replace

import numpy as np
from array_type import UInt8Array
from image_tools import Interpolation

from ..image_validator import ImageValidator
from ..type_alias import ImageArray, MaskArray
from .method import DetectionMethod
from .parameter import DetectionParameters
from .result import DetectionResult


@dataclass(repr=False, eq=False)
class Detector[ParametersT: DetectionParameters](ABC):
    """
    Base class that gives every detector the same scaling and masking behaviour.

    :meth:`detect` is the whole public surface. It validates the inputs, scales the
    image and mask down to the working resolution, delegates to the subclass, maps the
    detections back to input-image coordinates, and applies the mask and keypoint cap.
    Subclasses only implement detection on an already prepared image.

    Because the mask is re-applied at the input resolution after remapping, masking is
    exact for every method, including the OpenCV backends that ignore the mask argument
    they are given.

    Attributes
    ----------
    parameters : ParametersT
        Configuration of this detector.
    """

    parameters: ParametersT

    @property
    def method(self) -> DetectionMethod:
        """
        Algorithm this detector runs.

        Returns
        -------
        DetectionMethod
            Method taken from the parameters.
        """
        return self.parameters.method

    def detect(
        self,
        image: ImageArray,
        mask: MaskArray | None = None,
    ) -> DetectionResult:
        """
        Detect keypoints in an image.

        Parameters
        ----------
        image : ImageArray
            Image with shape ``(H, W)`` or ``(H, W, C)``.
        mask : MaskArray | None
            Optional mask with shape ``(H, W)`` in input-image coordinates. Non-zero
            marks pixels the detector may use.

        Returns
        -------
        DetectionResult
            Keypoints in input-image coordinates, with descriptors when the method
            provides them. They arrive in the order the backend reported them, or
            ordered by descending response when ``max_keypoints`` is set — a cap is
            answered by ranking, and the ranking is kept rather than undone. The result
            carries the shape of ``image``.

        Raises
        ------
        ValueError
            If the image rank is unsupported, or if the mask shape does not match the
            image.
        """
        ImageValidator.validate_image(image)
        height, width = image.shape[:2]
        if mask is not None:
            ImageValidator.validate_mask(mask, (height, width))

        working_image = np.ascontiguousarray(
            self.parameters.image_resizer.resize(image), dtype=np.uint8
        )
        working_mask = None if mask is None else self._prepare_mask(mask)
        result = self._detect_prepared(working_image, working_mask)
        result = result.scaled(1.0 / self.parameters.scale_factor)
        return replace(
            self._apply_mask_and_cap(result, mask), image_shape=(int(height), int(width))
        )

    def _prepare_mask(self, mask: MaskArray) -> UInt8Array:
        """
        Bring a mask to the working resolution and to the values OpenCV expects.

        Parameters
        ----------
        mask : MaskArray
            Mask with shape ``(H, W)`` in input-image coordinates.

        Returns
        -------
        UInt8Array
            Mask with values ``0`` or ``255``, resized with nearest-neighbour sampling so
            that it stays binary.
        """
        # Viewing the comparison as uint8 avoids the int64 intermediate of np.where.
        binary_mask: UInt8Array = (mask != 0).view(np.uint8) * np.uint8(255)
        resizer = replace(self.parameters.image_resizer, interpolation=Interpolation.NEAREST)
        return np.ascontiguousarray(resizer.resize(binary_mask), dtype=np.uint8)

    def _apply_mask_and_cap(
        self,
        result: DetectionResult,
        mask: MaskArray | None,
    ) -> DetectionResult:
        """
        Drop masked-out keypoints and apply the keypoint cap in a single gather.

        Doing both at once matters because a gather copies every keypoint column and
        every descriptor row; applying the two filters in turn would copy them twice.

        A cap is answered by ranking the keypoints, and the ranking is kept, so a
        capped result is ordered by descending response. It is kept even when the cap
        turns out not to bind, because an ordering that depended on whether a detector
        happened to exceed its cap would change under the caller's feet.

        Parameters
        ----------
        result : DetectionResult
            Detections already mapped back to input-image coordinates.
        mask : MaskArray | None
            Mask in input-image coordinates, or ``None``.

        Returns
        -------
        DetectionResult
            Result holding the keypoints that survive both filters, ordered by
            descending response when a cap is set and in detector order otherwise.
        """
        keypoints = result.keypoints
        is_kept = None if mask is None else keypoints.within_mask(mask)
        cap = self.parameters.max_keypoints
        if cap is None:
            return result if is_kept is None else result.select(is_kept)
        return result.select(keypoints.strongest_indices(cap, is_kept))

    @abstractmethod
    def _detect_prepared(
        self,
        image: ImageArray,
        mask: UInt8Array | None,
    ) -> DetectionResult:
        """
        Detect keypoints on an image already scaled to the working resolution.

        Parameters
        ----------
        image : ImageArray
            Image at the working resolution.
        mask : UInt8Array | None
            Mask at the working resolution, with values ``0`` or ``255``. Implementations may
            pass it to their OpenCV backend or ignore it;
            :meth:`detect` applies the mask again at the input resolution either way.

        Returns
        -------
        DetectionResult
            Keypoints in working-image coordinates.
        """

    @abstractmethod
    def __str__(self) -> str:
        """
        Compact single-line summary.

        Returns
        -------
        str
            Detector class and the method it runs.
        """
