from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from ...image_processing import ArrayNormalizer, GrayscaleConverter
from ...type_alias import ImageArray, UInt8Array
from ..processor import FlowProcessor
from .parameter import FarnebackParameters
from .result import DenseFlowResult


@dataclass(repr=False, eq=False)
class FarnebackFlow(FlowProcessor[FarnebackParameters, DenseFlowResult]):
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

    def _prepare_frame(self, image: ImageArray) -> ImageArray:
        """
        Reduce a scaled frame to the single channel Farneback expects.

        Parameters
        ----------
        image : ImageArray
            Frame already scaled to the working resolution.

        Returns
        -------
        ImageArray
            Grayscale frame with shape ``(H, W)``.
        """
        return GrayscaleConverter.to_grayscale(image)

    def _run_prepared(
        self,
        source_image: ImageArray,
        target_image: ImageArray,
        mask: UInt8Array | None,
        original_shape: tuple[int, int],
    ) -> DenseFlowResult:
        """
        Compute the dense field and restore the input resolution.

        Parameters
        ----------
        source_image : ImageArray
            Prepared first frame at working resolution.
        target_image : ImageArray
            Prepared second frame at working resolution.
        mask : UInt8Array | None
            Ignored; Farneback computes flow everywhere.
        original_shape : tuple[int, int]
            ``(height, width)`` of the input frames.

        Returns
        -------
        DenseFlowResult
            Field at the input resolution, with displacements in input-frame pixels.
        """
        working_height, working_width = source_image.shape[:2]
        flow = ArrayNormalizer.to_float32(
            cv2.calcOpticalFlowFarneback(
                prev=source_image,
                next=target_image,
                flow=np.zeros((working_height, working_width, 2), dtype=np.float32),
                pyr_scale=self.parameters.pyramid_scale,
                levels=self.parameters.level_count,
                winsize=self.parameters.window_size,
                iterations=self.parameters.iteration_count,
                poly_n=self.parameters.polynomial_size,
                poly_sigma=self.parameters.polynomial_sigma,
                flags=self._flags(),
            )
        )
        height, width = original_shape
        return DenseFlowResult(flow=flow).resized_to(
            height=height,
            width=width,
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
            "FarnebackFlow("
            f"level_count={self.parameters.level_count}, "
            f"window_size={self.parameters.window_size}, "
            f"scale_factor={self.parameters.scale_factor})"
        )
