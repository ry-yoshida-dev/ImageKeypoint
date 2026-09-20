from enum import Enum


class GeometricModel(Enum):
    """
    Geometric relation fitted to a set of matched coordinates.

    Attributes
    ----------
    FUNDAMENTAL : GeometricModel
        Fundamental matrix, relating two views of a general three-dimensional scene.
    HOMOGRAPHY : GeometricModel
        Homography, relating two views of a plane or two views from a pure rotation.
    """

    FUNDAMENTAL = "fundamental"
    HOMOGRAPHY = "homography"

    @property
    def minimum_point_count(self) -> int:
        """
        Smallest number of correspondences the model can be fitted from.

        Returns
        -------
        int
            Seven for the fundamental matrix, four for a homography.
        """
        match self:
            case GeometricModel.FUNDAMENTAL:
                return 7
            case GeometricModel.HOMOGRAPHY:
                return 4
