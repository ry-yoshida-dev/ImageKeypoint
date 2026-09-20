from __future__ import annotations

from enum import Enum

import cv2

from .model import GeometricModel


class RobustEstimator(Enum):
    """
    Robust fitting scheme used to separate inliers from outliers.

    Attributes
    ----------
    RANSAC : RobustEstimator
        Classic random sample consensus.
    LMEDS : RobustEstimator
        Least median of squares. Needs no threshold but assumes at most half the
        correspondences are wrong.
    MAGSAC : RobustEstimator
        Marginalising sample consensus, which is far less sensitive to the threshold.
    USAC_DEFAULT : RobustEstimator
        OpenCV's universal framework with balanced settings.
    USAC_ACCURATE : RobustEstimator
        Universal framework tuned for accuracy over speed.
    USAC_FAST : RobustEstimator
        Universal framework tuned for speed over accuracy.
    USAC_PARALLEL : RobustEstimator
        Universal framework running its sampling across threads.
    USAC_PROSAC : RobustEstimator
        Progressive sampling, which expects the correspondences sorted best first.
    """

    RANSAC = "ransac"
    LMEDS = "lmeds"
    MAGSAC = "magsac"
    USAC_DEFAULT = "usac_default"
    USAC_ACCURATE = "usac_accurate"
    USAC_FAST = "usac_fast"
    USAC_PARALLEL = "usac_parallel"
    USAC_PROSAC = "usac_prosac"

    def cv2_flag(self, model: GeometricModel) -> int:
        """
        OpenCV method constant for this scheme and model.

        ``MAGSAC`` resolves to ``cv2.USAC_MAGSAC`` for both models. The older
        ``cv2.MAGSAC`` constant shares its value with ``cv2.FM_8POINT``, so passing it
        to a fundamental matrix estimate silently selects the plain eight-point solver.

        Parameters
        ----------
        model : GeometricModel
            Relation being fitted, which decides whether the fundamental-matrix
            constants apply.

        Returns
        -------
        int
            Value for the ``method`` argument of ``cv2.findFundamentalMat`` or
            ``cv2.findHomography``.
        """
        match self:
            case RobustEstimator.RANSAC:
                match model:
                    case GeometricModel.FUNDAMENTAL:
                        return cv2.FM_RANSAC
                    case GeometricModel.HOMOGRAPHY:
                        return cv2.RANSAC
            case RobustEstimator.LMEDS:
                match model:
                    case GeometricModel.FUNDAMENTAL:
                        return cv2.FM_LMEDS
                    case GeometricModel.HOMOGRAPHY:
                        return cv2.LMEDS
            case RobustEstimator.MAGSAC:
                return cv2.USAC_MAGSAC
            case RobustEstimator.USAC_DEFAULT:
                return cv2.USAC_DEFAULT
            case RobustEstimator.USAC_ACCURATE:
                return cv2.USAC_ACCURATE
            case RobustEstimator.USAC_FAST:
                return cv2.USAC_FAST
            case RobustEstimator.USAC_PARALLEL:
                return cv2.USAC_PARALLEL
            case RobustEstimator.USAC_PROSAC:
                return cv2.USAC_PROSAC
