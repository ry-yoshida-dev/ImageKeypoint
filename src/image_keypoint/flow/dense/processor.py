from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from array_type import Float32Array
from image_tools import ChannelConverter

from ...image_processing import ArrayNormalizer
from ...type_alias import ImageArray, MaskArray
from ..processor import FlowProcessor
from .parameter import FarnebackParameters
from .result import DenseFlowResult

NO_INITIAL_FLOW: Float32Array = np.empty((0, 0), dtype=np.float32)


@dataclass(repr=False, eq=False)
class FarnebackFlowProcessor(FlowProcessor[FarnebackParameters]):
    """
    Dense optical flow from ``cv2.calcOpticalFlowFarneback``.

    Farneback estimates a displacement for every pixel and has no way to restrict that
    to a region, so a mask passed to :meth:`run` is validated and then ignored. Apply it
    afterwards with ``result.select(mask)``, which gathers the displacements of the
    masked pixels.

    Attributes
    ----------
    parameters : FarnebackParameters
        Configuration of this processor.
    """

    parameters: FarnebackParameters

    def run(
        self,
        source_image: ImageArray,
        target_image: ImageArray,
        mask: MaskArray | None = None,
    ) -> DenseFlowResult:
        """
        Compute the dense field and restore the input resolution.

        Parameters
        ----------
        source_image : ImageArray
            First frame, with shape ``(H, W)`` or ``(H, W, C)``.
        target_image : ImageArray
            Second frame, with the same spatial shape as ``source_image``.
        mask : MaskArray | None
            Validated and then ignored; Farneback computes flow everywhere. Apply it
            afterwards with ``result.select(mask)``.

        Returns
        -------
        DenseFlowResult
            Field at the input resolution, with displacements in input-frame pixels.

        Raises
        ------
        ValueError
            If the frames are misshapen or disagree in size, or if the mask does not
            match them.
        """
        frames = self.prepare(source_image, target_image, mask)
        flow = ArrayNormalizer.to_float32(
            cv2.calcOpticalFlowFarneback(
                prev=ChannelConverter.to_grayscale(frames.source),
                next=ChannelConverter.to_grayscale(frames.target),
                flow=NO_INITIAL_FLOW,
                pyr_scale=self.parameters.pyramid_scale,
                levels=self.parameters.level_count,
                winsize=self.parameters.window_size,
                iterations=self.parameters.iteration_count,
                poly_n=self.parameters.polynomial_size,
                poly_sigma=self.parameters.polynomial_sigma,
                flags=self._flags(),
            )
        )
        return DenseFlowResult(flow=flow).resized_to(
            height=frames.original_height,
            width=frames.original_width,
            interpolation=self.parameters.interpolation,
        )

    def _flags(self) -> int:
        """
        Assemble the OpenCV flag word for the configured options.

        Returns
        -------
        int
            Value for the ``flags`` argument of ``cv2.calcOpticalFlowFarneback``.
        """
        if self.parameters.is_gaussian_window_used:
            return cv2.OPTFLOW_FARNEBACK_GAUSSIAN
        return 0

    def __str__(self) -> str:
        """
        Compact single-line summary.

        Returns
        -------
        str
            Pyramid depth, window size and scale factor.
        """
        return (
            "FarnebackFlowProcessor("
            f"level_count={self.parameters.level_count}, "
            f"window_size={self.parameters.window_size}, "
            f"scale_factor={self.parameters.scale_factor})"
        )
