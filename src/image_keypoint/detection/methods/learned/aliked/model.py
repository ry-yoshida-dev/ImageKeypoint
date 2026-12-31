from __future__ import annotations

from enum import Enum


class AlikedModel(Enum):
    """
    Published ALIKED networks.

    Attributes
    ----------
    T16 : AlikedModel
        Tiny network with 16 sampling positions per descriptor. 64 dimensions.
    N16 : AlikedModel
        Normal network with 16 positions. 128 dimensions. The one LightGlue was trained on.
    N16_ROT : AlikedModel
        ``N16`` trained with rotated images, for views turned against each other.
    N32 : AlikedModel
        Normal network with 32 positions, the most accurate and slowest. 128 dimensions.
    """

    T16 = "aliked-t16"
    N16 = "aliked-n16"
    N16_ROT = "aliked-n16rot"
    N32 = "aliked-n32"

    @property
    def stage_dimensions(self) -> tuple[int, int, int, int]:
        """
        Channels of the four stages of the backbone.

        Returns
        -------
        tuple[int, int, int, int]
            Channels from the finest stage to the coarsest.
        """
        return (8, 16, 32, 64) if self is AlikedModel.T16 else (16, 32, 64, 128)

    @property
    def descriptor_dimension(self) -> int:
        """
        Length of one descriptor.

        Returns
        -------
        int
            64 for the tiny network, otherwise 128.
        """
        return 64 if self is AlikedModel.T16 else 128

    @property
    def sample_count(self) -> int:
        """
        Number of positions sampled around a keypoint for its descriptor.

        Returns
        -------
        int
            32 for ``N32``, otherwise 16.
        """
        return 32 if self is AlikedModel.N32 else 16
