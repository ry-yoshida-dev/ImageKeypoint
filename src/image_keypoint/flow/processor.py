from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from ..image_processing import ImageScaler, ImageValidator
from ..type_alias import ImageArray, MaskArray, UInt8Array
from .parameter import FlowParameters


@dataclass(repr=False, eq=False)
class FlowProcessor[ParametersT: FlowParameters, ResultT](ABC):
    """
    Base class that gives every flow processor the same validation and scaling.

    :meth:`run` validates the frame pair, scales both frames and the mask to the working
    resolution, delegates to the subclass, and leaves the subclass to map its own result
    back to the input resolution, since dense and sparse results are restored
    differently.

    Attributes
    ----------
    parameters : ParametersT
        Configuration of this processor.
    """

    parameters: ParametersT

    @property
    def image_scaler(self) -> ImageScaler:
        """
        Scaler mapping between input and working resolution.

        Returns
        -------
        ImageScaler
            Scaler taken from the parameters.
        """
        return self.parameters.image_scaler

    def run(
        self,
        source_image: ImageArray,
        target_image: ImageArray,
        mask: MaskArray | None = None,
    ) -> ResultT:
        """
        Compute optical flow from one frame to the next.

        Parameters
        ----------
        source_image : ImageArray
            First frame, with shape ``(H, W)`` or ``(H, W, C)``.
        target_image : ImageArray
            Second frame, with the same spatial shape as ``source_image``.
        mask : MaskArray | None
            Optional mask with shape ``(H, W)`` in input-frame coordinates. Non-zero
            marks the region of interest. How it is used depends on the processor.

        Returns
        -------
        ResultT
            Flow result in input-frame coordinates.

        Raises
        ------
        ValueError
            If the frames are misshapen or disagree in size, or if the mask does not
            match them.
        """
        ImageValidator.validate_image_pair(source_image, target_image)
        height, width = source_image.shape[:2]
        if mask is not None:
            ImageValidator.validate_mask(mask, (height, width))

        scaler = self.image_scaler
        return self._run_prepared(
            self._prepare_frame(scaler.scale_image(source_image)),
            self._prepare_frame(scaler.scale_image(target_image)),
            None if mask is None else scaler.scale_mask(mask),
            (height, width),
        )

    @abstractmethod
    def _prepare_frame(self, image: ImageArray) -> ImageArray:
        """
        Convert a scaled frame into the channel layout the backend needs.

        Parameters
        ----------
        image : ImageArray
            Frame already scaled to the working resolution.

        Returns
        -------
        ImageArray
            Frame ready for the backend.
        """

    @abstractmethod
    def _run_prepared(
        self,
        source_image: ImageArray,
        target_image: ImageArray,
        mask: UInt8Array | None,
        original_shape: tuple[int, int],
    ) -> ResultT:
        """
        Compute flow on prepared frames and restore the input resolution.

        Parameters
        ----------
        source_image : ImageArray
            Prepared first frame at working resolution.
        target_image : ImageArray
            Prepared second frame at working resolution.
        mask : UInt8Array | None
            Prepared mask at working resolution, with values ``0`` or ``255``.
        original_shape : tuple[int, int]
            ``(height, width)`` of the input frames, for mapping the result back.

        Returns
        -------
        ResultT
            Flow result in input-frame coordinates.
        """

    @abstractmethod
    def __str__(self) -> str:
        """
        Compact single-line summary.

        Returns
        -------
        str
            Processor class and its notable settings.
        """
