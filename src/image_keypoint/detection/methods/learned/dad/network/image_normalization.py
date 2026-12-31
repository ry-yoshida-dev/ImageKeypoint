from __future__ import annotations

import torch


class ImageNormalization:
    """Normalization of images before a network."""

    @staticmethod
    def imagenet(pixels: torch.Tensor) -> torch.Tensor:
        """
        Subtract the mean of ImageNet and divide by its standard deviation.

        Parameters
        ----------
        pixels : torch.Tensor
            RGB values in ``[0, 1]``, shape ``(B, 3, H, W)``.

        Returns
        -------
        torch.Tensor
            Normalized values of the same shape.
        """
        mean = pixels.new_tensor([0.485, 0.456, 0.406])[:, None, None]
        deviation = pixels.new_tensor([0.229, 0.224, 0.225])[:, None, None]
        return (pixels - mean) / deviation
