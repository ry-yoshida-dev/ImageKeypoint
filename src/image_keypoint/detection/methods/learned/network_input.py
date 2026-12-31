from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from array_type import UInt8Array
from inference_engine import HostUploader, TorchDevicePlacement

from ....image_processing import ChannelConverter
from ....type_alias import ImageArray


@dataclass(frozen=True, eq=False)
class NetworkInput:
    """
    An image as a network reads it, and how its pixels map back to the image.

    Attributes
    ----------
    pixels : torch.Tensor
        RGB values in ``[0, 1]``, shape ``(1, 3, H, W)``, in the precision of the network.
    is_allowed : torch.Tensor | None
        Pixels keypoints may lie on, shape ``(H, W)``, or ``None`` for all of them.
    scale_x : float
        Width of ``pixels`` divided by the width of the image.
    scale_y : float
        Height of ``pixels`` divided by the height of the image.
    """

    pixels: torch.Tensor
    is_allowed: torch.Tensor | None
    scale_x: float
    scale_y: float

    @classmethod
    def from_image(
        cls,
        image: ImageArray,
        mask: UInt8Array | None,
        shape: tuple[int, int],
        placement: TorchDevicePlacement,
    ) -> NetworkInput:
        """
        Resize an image and move it to the device of the network.

        Parameters
        ----------
        image : ImageArray
            Grayscale, BGR or BGRA image.
        mask : UInt8Array | None
            Mask of the image, non-zero where keypoints are allowed, or ``None``.
        shape : tuple[int, int]
            ``(height, width)`` to resize to.
        placement : TorchDevicePlacement
            Device and precision of the network.

        Returns
        -------
        NetworkInput
            The input of the network.
        """
        height, width = image.shape[:2]
        rgb = ChannelConverter.to_bgr(image)[:, :, ::-1].copy()
        pixels = HostUploader.view(rgb).permute(2, 0, 1)[None].float() / 255.0
        if (height, width) != shape:
            # Antialiased on the CPU, as not every device has it. Bicubic overshoots at edges.
            pixels = F.interpolate(
                pixels, size=shape, mode="bicubic", align_corners=False, antialias=True
            ).clamp(0.0, 1.0)
        is_allowed: torch.Tensor | None = None
        if mask is not None:
            values = HostUploader.view(mask.copy())[None, None].float()
            is_allowed = F.interpolate(values, size=shape, mode="nearest-exact")[0, 0] > 0
            is_allowed = is_allowed.to(placement.device)
        return cls(
            pixels=placement.to_model_input(pixels),
            is_allowed=is_allowed,
            scale_x=shape[1] / width,
            scale_y=shape[0] / height,
        )

    @property
    def shape(self) -> tuple[int, int]:
        """
        Size of the input.

        Returns
        -------
        tuple[int, int]
            ``(height, width)`` in pixels.
        """
        return int(self.pixels.shape[-2]), int(self.pixels.shape[-1])

    def to_image_coordinates(self, coordinates: torch.Tensor) -> torch.Tensor:
        """
        Map positions in the input back to the image.

        Parameters
        ----------
        coordinates : torch.Tensor
            ``(x, y)`` with pixel centres at integers, shape ``(K, 2)``.

        Returns
        -------
        torch.Tensor
            The positions in the image, with pixel centres at integers.
        """
        scale = coordinates.new_tensor([self.scale_x, self.scale_y])
        return (coordinates + 0.5) / scale - 0.5
