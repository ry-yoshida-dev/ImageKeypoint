from __future__ import annotations

from enum import Enum
from typing import TYPE_CHECKING

from ..descriptor import DescriptorKind

if TYPE_CHECKING:
    from .parameters import DetectionParameters, HarrisParameters, ShiTomasiParameters

    type ParameterClass = type[DetectionParameters | HarrisParameters | ShiTomasiParameters]


class DetectionMethod(Enum):
    """
    Keypoint detection algorithms exposed by this package.

    Each member knows which parameter class configures it, which descriptor family it
    produces, and which invariances it offers, so a caller can pick a method and derive
    the rest of the pipeline from it.

    Attributes
    ----------
    SIFT : DetectionMethod
        Scale-invariant feature transform. Float descriptors.
    ORB : DetectionMethod
        Oriented FAST and rotated BRIEF. Binary descriptors.
    BRISK : DetectionMethod
        Binary robust invariant scalable keypoints. Binary descriptors.
    AKAZE : DetectionMethod
        Accelerated KAZE with the default MLDB descriptor. Binary descriptors.
    KAZE : DetectionMethod
        Nonlinear scale space features. Float descriptors.
    FAST : DetectionMethod
        Features from accelerated segment test. Corners only.
    AGAST : DetectionMethod
        Adaptive and generic accelerated segment test. Corners only.
    MSER : DetectionMethod
        Maximally stable extremal regions. Region centres only.
    SIMPLE_BLOB : DetectionMethod
        Threshold-and-group blob detector. Blob centres only.
    HARRIS : DetectionMethod
        Harris corner response. Corners only.
    SHI_TOMASI : DetectionMethod
        Minimum-eigenvalue corners from ``cv2.goodFeaturesToTrack``. Corners only.
    """

    SIFT = "SIFT"
    ORB = "ORB"
    BRISK = "BRISK"
    AKAZE = "AKAZE"
    KAZE = "KAZE"
    FAST = "FAST"
    AGAST = "AGAST"
    MSER = "MSER"
    SIMPLE_BLOB = "SimpleBlob"
    HARRIS = "Harris"
    SHI_TOMASI = "ShiTomasi"

    @property
    def descriptor_kind(self) -> DescriptorKind:
        """
        Descriptor family this method produces natively.

        Enabling ``DetectionParameters.is_brief_applied`` adds binary descriptors to a
        method reported here as ``NONE``.

        Returns
        -------
        DescriptorKind
            Family of the descriptors returned alongside the keypoints.
        """
        match self:
            case DetectionMethod.SIFT | DetectionMethod.KAZE:
                return DescriptorKind.FLOAT
            case DetectionMethod.ORB | DetectionMethod.BRISK | DetectionMethod.AKAZE:
                return DescriptorKind.BINARY
            case _:
                return DescriptorKind.NONE

    @property
    def is_descriptor_available(self) -> bool:
        """
        Whether this method computes descriptors on its own.

        Returns
        -------
        bool
            ``True`` for SIFT, KAZE, ORB, BRISK and AKAZE.
        """
        return self.descriptor_kind.is_matchable

    @property
    def is_brief_supported(self) -> bool:
        """
        Whether BRIEF descriptors can be attached to this method's keypoints.

        BRIEF needs no scale or orientation from the detector, so it can extend any
        corner or blob detector that OpenCV drives through ``cv2.Feature2D``.

        Returns
        -------
        bool
            ``True`` for the corner and blob detectors that produce no descriptors.
        """
        return self in (
            DetectionMethod.FAST,
            DetectionMethod.AGAST,
            DetectionMethod.MSER,
            DetectionMethod.SIMPLE_BLOB,
            DetectionMethod.ORB,
            DetectionMethod.BRISK,
        )

    @property
    def is_scale_invariant(self) -> bool:
        """
        Whether detections survive a change of image scale.

        Returns
        -------
        bool
            ``True`` for the pyramid-based feature detectors.
        """
        return self in (
            DetectionMethod.SIFT,
            DetectionMethod.KAZE,
            DetectionMethod.AKAZE,
            DetectionMethod.ORB,
            DetectionMethod.BRISK,
        )

    @property
    def is_rotation_invariant(self) -> bool:
        """
        Whether descriptors survive a rotation of the image.

        Returns
        -------
        bool
            ``True`` for the methods that estimate a keypoint orientation.
        """
        return self in (
            DetectionMethod.SIFT,
            DetectionMethod.KAZE,
            DetectionMethod.AKAZE,
            DetectionMethod.ORB,
            DetectionMethod.BRISK,
        )

    @property
    def is_feature2d_backed(self) -> bool:
        """
        Whether OpenCV drives this method through a ``cv2.Feature2D`` instance.

        Returns
        -------
        bool
            ``False`` only for Harris and Shi-Tomasi, which call free functions.
        """
        return self not in (DetectionMethod.HARRIS, DetectionMethod.SHI_TOMASI)

    @property
    def parameter_class(self) -> ParameterClass:
        """
        Parameter class that configures this method.

        Returns
        -------
        ParameterClass
            ``HarrisParameters`` for Harris, ``ShiTomasiParameters`` for Shi-Tomasi and
            ``DetectionParameters`` for every ``cv2.Feature2D`` method.
        """
        match self:
            case DetectionMethod.HARRIS:
                from .parameters import HarrisParameters

                return HarrisParameters
            case DetectionMethod.SHI_TOMASI:
                from .parameters import ShiTomasiParameters

                return ShiTomasiParameters
            case _:
                from .parameters import DetectionParameters

                return DetectionParameters
