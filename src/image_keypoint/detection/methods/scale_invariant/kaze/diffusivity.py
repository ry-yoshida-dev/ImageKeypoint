from __future__ import annotations

from enum import Enum

from ....feature2d import OpenCVNamespace


class Diffusivity(Enum):
    """
    Conductance function driving the nonlinear scale space of KAZE and AKAZE.

    Attributes
    ----------
    PM_G1 : Diffusivity
        Perona-Malik with an exponential conductance, which favours wide edges.
    PM_G2 : Diffusivity
        Perona-Malik with a rational conductance. OpenCV's default.
    WEICKERT : Diffusivity
        Weickert conductance, which sharpens edges more aggressively.
    CHARBONNIER : Diffusivity
        Charbonnier conductance, the most diffusive of the four.
    """

    PM_G1 = "pm_g1"
    PM_G2 = "pm_g2"
    WEICKERT = "weickert"
    CHARBONNIER = "charbonnier"

    @property
    def cv2_flag(self) -> int:
        """
        OpenCV constant for this conductance function.

        Returns
        -------
        int
            Value for the ``diffusivity`` argument of ``cv2.KAZE_create`` and
            ``cv2.AKAZE_create``.
        """
        match self:
            case Diffusivity.PM_G1:
                return OpenCVNamespace.constant("KAZE_DIFF_PM_G1", "KAZE diffusivity PM_G1")
            case Diffusivity.PM_G2:
                return OpenCVNamespace.constant("KAZE_DIFF_PM_G2", "KAZE diffusivity PM_G2")
            case Diffusivity.WEICKERT:
                return OpenCVNamespace.constant("KAZE_DIFF_WEICKERT", "KAZE diffusivity Weickert")
            case Diffusivity.CHARBONNIER:
                return OpenCVNamespace.constant(
                    "KAZE_DIFF_CHARBONNIER", "KAZE diffusivity Charbonnier"
                )
