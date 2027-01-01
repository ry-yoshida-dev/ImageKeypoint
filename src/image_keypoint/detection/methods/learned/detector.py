from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np
import torch
from array_type import UInt8Array
from inference_engine import TorchDevicePlacement

from ....keypoint_array import KeypointArray
from ....type_alias import ImageArray
from ...detector import Detector
from ...result import DetectionResult
from .features import NetworkFeatures
from .network_input import NetworkInput
from .parameter import LearnedDetectionParameters


@dataclass(repr=False, eq=False)
class LearnedDetector[ParametersT: LearnedDetectionParameters](Detector[ParametersT], ABC):
    """
    Base class of the detectors that are neural networks.

    It resizes the image for the network, runs the subclass without gradients, and maps the
    keypoints back. Subclasses build their network from the parameters and extract features
    from a prepared input.

    Attributes
    ----------
    placement : TorchDevicePlacement
        Device and precision the network runs in, chosen during initialisation.
    """

    placement: TorchDevicePlacement = field(init=False)

    def __post_init__(self) -> None:
        self.placement = TorchDevicePlacement(self.parameters.device, self.parameters.precision)

    def _detect_prepared(self, image: ImageArray, mask: UInt8Array | None) -> DetectionResult:
        """
        Detect keypoints on an image already scaled to the working resolution.

        Parameters
        ----------
        image : ImageArray
            Working image.
        mask : UInt8Array | None
            Working mask, or ``None``. Pixels outside it are never picked, so they do not
            use up ``feature_count``.

        Returns
        -------
        DetectionResult
            Keypoints in working-image coordinates, by descending score.
        """
        height, width = image.shape[:2]
        shape = self._network_shape(int(height), int(width))
        with torch.inference_mode():
            network_input = NetworkInput.from_image(image, mask, shape, self.placement)
            features = self._extract(network_input, image)
            coordinates = network_input.to_image_coordinates(features.coordinates)
            descriptors = features.descriptors
            return DetectionResult(
                method=self.method,
                keypoints=KeypointArray.from_coordinates(
                    np.ascontiguousarray(coordinates.float().cpu().numpy(), dtype=np.float32),
                    responses=np.ascontiguousarray(
                        features.scores.float().cpu().numpy(), dtype=np.float32
                    ),
                ),
                descriptors=None
                if descriptors is None
                else np.ascontiguousarray(descriptors.float().cpu().numpy(), dtype=np.float32),
            )

    def _network_shape(self, height: int, width: int) -> tuple[int, int]:
        """
        Choose the size the image is resized to.

        Parameters
        ----------
        height : int
            Height of the working image.
        width : int
            Width of the working image.

        Returns
        -------
        tuple[int, int]
            ``(height, width)`` for the network.
        """
        long_side = self.parameters.input_long_side
        if long_side is None:
            return height, width
        scale = long_side / max(height, width)
        return max(1, round(height * scale)), max(1, round(width * scale))

    @abstractmethod
    def _extract(self, network_input: NetworkInput, image: ImageArray) -> NetworkFeatures:
        """
        Run the network.

        Parameters
        ----------
        network_input : NetworkInput
            Resized image and mask.
        image : ImageArray
            Working image, for networks that read it at another size too.

        Returns
        -------
        NetworkFeatures
            Keypoints in the pixels of ``network_input``, by descending score.
        """

    def __str__(self) -> str:
        """
        Compact single-line summary.

        Returns
        -------
        str
            Detector class, device and precision.
        """
        return (
            f"{type(self).__name__}(device={self.placement.device}, "
            f"precision={self.placement.precision.value})"
        )
