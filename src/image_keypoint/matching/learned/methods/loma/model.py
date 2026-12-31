from __future__ import annotations

from enum import Enum

from .....detection.methods.learned import DedodeModel


class LomaModel(Enum):
    """
    Published LoMa matchers, each for the descriptor named by `descriptor_model`.

    The matcher alone is small next to that descriptor, except for the largest two.

    Attributes
    ----------
    LOMA_B64 : LomaModel
        256 channels over the lightest descriptor. The fastest.
    LOMA_B128 : LomaModel
        256 channels over a VGG-19 descriptor.
    LOMA_B : LomaModel
        256 channels over the descriptor with DINOv2.
    LOMA_L : LomaModel
        512 channels over the same descriptor.
    LOMA_G : LomaModel
        1024 channels over the same descriptor. The most accurate.
    LOMA_R : LomaModel
        ``LOMA_B`` trained for views turned against each other.
    COMMERCIAL_LOMA_B : LomaModel
        ``LOMA_B`` trained only on data whose license permits commercial use.
    COMMERCIAL_LOMA_L : LomaModel
        ``LOMA_L`` trained in the same way.
    COMMERCIAL_LOMA_G : LomaModel
        ``LOMA_G`` trained in the same way.
    """

    LOMA_B64 = "loma_b64"
    LOMA_B128 = "loma_b128"
    LOMA_B = "loma_b"
    LOMA_L = "loma_l"
    LOMA_G = "loma_g"
    LOMA_R = "loma_r"
    COMMERCIAL_LOMA_B = "commercial_loma_b"
    COMMERCIAL_LOMA_L = "commercial_loma_l"
    COMMERCIAL_LOMA_G = "commercial_loma_g"

    @property
    def dimension(self) -> int:
        """
        Channels of the matcher.

        Returns
        -------
        int
            256, 512 or 1024.
        """
        match self:
            case LomaModel.LOMA_L | LomaModel.COMMERCIAL_LOMA_L:
                return 512
            case LomaModel.LOMA_G | LomaModel.COMMERCIAL_LOMA_G:
                return 1024
            case _:
                return 256

    @property
    def descriptor_model(self) -> DedodeModel:
        """
        Descriptor the matcher was trained with.

        Returns
        -------
        DedodeModel
            Value for ``DadParameters.descriptor``.
        """
        match self:
            case LomaModel.LOMA_B64:
                return DedodeModel.LOMA_B64
            case LomaModel.LOMA_B128:
                return DedodeModel.LOMA_B128
            case LomaModel.LOMA_B | LomaModel.LOMA_L | LomaModel.LOMA_G:
                return DedodeModel.LOMA_G256
            case LomaModel.LOMA_R:
                return DedodeModel.LOMA_R256
            case (
                LomaModel.COMMERCIAL_LOMA_B
                | LomaModel.COMMERCIAL_LOMA_L
                | LomaModel.COMMERCIAL_LOMA_G
            ):
                return DedodeModel.COMMERCIAL_G256
