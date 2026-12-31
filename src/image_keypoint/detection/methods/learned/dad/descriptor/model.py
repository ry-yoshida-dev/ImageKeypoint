from __future__ import annotations

from enum import Enum


class DedodeModel(Enum):
    """
    DeDoDe descriptors published with LoMa, each trained together with its matchers.

    Descriptors of different models are not comparable, even at the same length.

    Attributes
    ----------
    LOMA_B64 : DedodeModel
        VGG-11 encoder, 64 dimensions. The fastest.
    LOMA_B128 : DedodeModel
        VGG-19 encoder, 128 dimensions.
    LOMA_G256 : DedodeModel
        VGG-19 and DINOv2 ViT-L encoders, 256 dimensions. The most accurate, and about
        ten times the parameters of ``LOMA_B128``.
    LOMA_R256 : DedodeModel
        ``LOMA_G256`` trained for views turned against each other.
    COMMERCIAL_G256 : DedodeModel
        ``LOMA_G256`` trained only on data whose license permits commercial use.
    """

    LOMA_B64 = "loma_b64"
    LOMA_B128 = "loma_b128"
    LOMA_G256 = "loma_g256"
    LOMA_R256 = "loma_r256"
    COMMERCIAL_G256 = "commercial_g256"

    @property
    def dimension(self) -> int:
        """
        Length of one descriptor.

        Returns
        -------
        int
            64, 128 or 256.
        """
        match self:
            case DedodeModel.LOMA_B64:
                return 64
            case DedodeModel.LOMA_B128:
                return 128
            case DedodeModel.LOMA_G256 | DedodeModel.LOMA_R256 | DedodeModel.COMMERCIAL_G256:
                return 256

    @property
    def is_transformer_used(self) -> bool:
        """
        Whether a DINOv2 vision transformer encodes the image beside the VGG.

        Returns
        -------
        bool
            ``True`` for the models of 256 dimensions.
        """
        return self.dimension == 256

    @property
    def weights_name(self) -> str:
        """
        Name of the published file that holds this descriptor.

        Returns
        -------
        str
            Entry of `LomaWeights`; the smallest file, where several hold it.
        """
        match self:
            case DedodeModel.LOMA_B64 | DedodeModel.LOMA_B128:
                return str(self.value)
            case DedodeModel.LOMA_G256:
                return "loma_b"
            case DedodeModel.LOMA_R256:
                return "loma_r"
            case DedodeModel.COMMERCIAL_G256:
                return "commercial_loma_b"
