from __future__ import annotations

from typing import Protocol

from ..type_alias import ImageArray, MaskArray
from .result import DetectionResult


class KeypointDetection(Protocol):
    """
    Anything that turns an image into a :class:`DetectionResult`.

    Consumers such as the sparse flow processor accept this protocol so that any
    detector, or a caller's own implementation, can seed them.
    """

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
            Keypoints in input-image coordinates, with descriptors when available.
        """
        ...
