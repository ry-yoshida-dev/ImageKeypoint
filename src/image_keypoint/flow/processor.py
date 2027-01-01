from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

from ..image_validator import ImageValidator
from ..type_alias import ImageArray, MaskArray
from .parameter import FlowParameters
from .prepared_frames import PreparedFrames


@dataclass(repr=False, eq=False)
class FlowProcessor[ParametersT: FlowParameters](ABC):
    """
    Base class that gives every flow processor the same validation and scaling.

    Subclasses declare their own ``run``, because what a caller may pass differs between
    them: dense flow takes a frame pair, sparse flow also accepts the points to track.
    What they share is :meth:`prepare`, which validates the pair and scales both frames
    to the working resolution.

    Channel conversion is deliberately left to the subclass. RLOF needs the same frame
    in two layouts — colour for the tracker, grayscale for the estimate seeding it — so
    a single layout fixed here would have it convert one into the other and put a
    grayscale input through a colour round trip to get back where it started.

    Attributes
    ----------
    parameters : ParametersT
        Configuration of this processor.
    """

    parameters: ParametersT

    def validate(
        self,
        source_image: ImageArray,
        target_image: ImageArray,
        mask: MaskArray | None = None,
    ) -> None:
        """
        Check that a frame pair and its mask can be processed.

        :meth:`prepare` calls this first, so a caller that only prepares need not. It is
        separate so that a processor which may finish without touching the frames — as
        sparse tracking does when it is given no keypoints — can still reject bad input
        before taking that shortcut.

        Parameters
        ----------
        source_image : ImageArray
            First frame, with shape ``(H, W)`` or ``(H, W, C)``.
        target_image : ImageArray
            Second frame, with the same spatial shape as ``source_image``.
        mask : MaskArray | None
            Optional mask with shape ``(H, W)`` in input-frame coordinates.

        Raises
        ------
        ValueError
            If the frames are misshapen or disagree in size, or if the mask does not
            match them.
        """
        ImageValidator.validate_image(source_image)
        ImageValidator.validate_image(target_image)
        if source_image.shape[:2] != target_image.shape[:2]:
            raise ValueError(
                "source_image and target_image must share the same spatial shape: "
                + f"{source_image.shape[:2]} != {target_image.shape[:2]}"
            )
        if mask is not None:
            ImageValidator.validate_mask(mask, source_image.shape[:2])

    def prepare(
        self,
        source_image: ImageArray,
        target_image: ImageArray,
        mask: MaskArray | None = None,
    ) -> PreparedFrames:
        """
        Validate a frame pair and bring it to the working resolution.

        Parameters
        ----------
        source_image : ImageArray
            First frame, with shape ``(H, W)`` or ``(H, W, C)``.
        target_image : ImageArray
            Second frame, with the same spatial shape as ``source_image``.
        mask : MaskArray | None
            Optional mask with shape ``(H, W)`` in input-frame coordinates. Validated
            against the frames and not otherwise used here; neither backend can
            restrict its computation to a region.

        Returns
        -------
        PreparedFrames
            Scaled frames in their input channel layout, and the input resolution needed
            to map results back.

        Raises
        ------
        ValueError
            If the frames are misshapen or disagree in size, or if the mask does not
            match them.
        """
        self.validate(source_image, target_image, mask)
        height, width = source_image.shape[:2]
        resizer = self.parameters.image_resizer
        return PreparedFrames(
            source=np.ascontiguousarray(resizer.resize(source_image), dtype=np.uint8),
            target=np.ascontiguousarray(resizer.resize(target_image), dtype=np.uint8),
            original_height=height,
            original_width=width,
        )

    @abstractmethod
    def __str__(self) -> str:
        """
        Compact single-line summary.

        Returns
        -------
        str
            Processor class and its notable settings.
        """
