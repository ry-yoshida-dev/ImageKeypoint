from __future__ import annotations

from dataclasses import dataclass

import torch
from inference_engine import HostUploader, TorchDevicePlacement

from ...detection import DetectionResult


@dataclass(frozen=True, eq=False)
class ImageFeatures:
    """
    The keypoints of one image as a matching network reads them, with a batch axis of one.

    Attributes
    ----------
    coordinates : torch.Tensor
        ``(x, y)`` in pixels in float32, from the left and top edges of the image, so that
        pixel centres lie at halves. Shape ``(1, K, 2)``.
    descriptors : torch.Tensor
        Descriptors in the precision of the network, shape ``(1, K, D)``.
    size : torch.Tensor
        ``(width, height)`` of the image, shape ``(2,)``.
    scales_and_orientations : torch.Tensor
        Diameter in pixels and angle in radians per keypoint, ``nan`` where the detector
        measures none. Shape ``(1, K, 2)``.
    """

    coordinates: torch.Tensor
    descriptors: torch.Tensor
    size: torch.Tensor
    scales_and_orientations: torch.Tensor

    @classmethod
    def from_detection(
        cls, result: DetectionResult, placement: TorchDevicePlacement
    ) -> ImageFeatures:
        """
        Move a detection result to the device of a network.

        Parameters
        ----------
        result : DetectionResult
            Detections with descriptors and an image shape.
        placement : TorchDevicePlacement
            Device and precision of the network.

        Returns
        -------
        ImageFeatures
            The input of the network.

        Raises
        ------
        ValueError
            If the result has no descriptors or no image shape.
        """
        if result.descriptors is None or result.image_shape is None:
            raise ValueError("a learned matcher needs descriptors and the image shape")
        height, width = result.image_shape
        device = placement.device
        keypoints = result.keypoints
        coordinates = HostUploader.view(keypoints.coordinates).to(device)
        sizes = HostUploader.view(keypoints.sizes)
        angles = HostUploader.view(keypoints.angles).deg2rad()
        return cls(
            coordinates=coordinates[None] + 0.5,
            descriptors=placement.to_model_input(HostUploader.view(result.descriptors))[None],
            size=torch.tensor([width, height], dtype=torch.float32, device=device),
            scales_and_orientations=torch.stack((sizes, angles), dim=-1)[None].to(device),
        )
