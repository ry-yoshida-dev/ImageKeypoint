from enum import Enum

import cv2


class Interpolation(Enum):
    """
    Interpolation modes available when resizing images and flow fields.

    Attributes
    ----------
    NEAREST : Interpolation
        Nearest-neighbour sampling. Preserves discrete labels and masks.
    LINEAR : Interpolation
        Bilinear sampling. The general-purpose default.
    LINEAR_EXACT : Interpolation
        Bit-exact bilinear sampling.
    CUBIC : Interpolation
        Bicubic sampling over a 4x4 neighbourhood.
    LANCZOS4 : Interpolation
        Lanczos sampling over an 8x8 neighbourhood.
    AREA : Interpolation
        Pixel-area relation. Preferred when downscaling by a large factor.
    """

    NEAREST = "nearest"
    LINEAR = "linear"
    LINEAR_EXACT = "linear_exact"
    CUBIC = "cubic"
    LANCZOS4 = "lanczos4"
    AREA = "area"

    @property
    def cv2_flag(self) -> int:
        """
        OpenCV interpolation constant for this mode.

        Returns
        -------
        int
            Value accepted by the ``interpolation`` argument of ``cv2.resize``.
        """
        match self:
            case Interpolation.NEAREST:
                return cv2.INTER_NEAREST
            case Interpolation.LINEAR:
                return cv2.INTER_LINEAR
            case Interpolation.LINEAR_EXACT:
                return cv2.INTER_LINEAR_EXACT
            case Interpolation.CUBIC:
                return cv2.INTER_CUBIC
            case Interpolation.LANCZOS4:
                return cv2.INTER_LANCZOS4
            case Interpolation.AREA:
                return cv2.INTER_AREA
