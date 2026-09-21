from __future__ import annotations

from enum import Enum
from typing import TYPE_CHECKING

from ..descriptor import DescriptorKind

if TYPE_CHECKING:
    from .parameters import DetectionParameters

    type ParameterClass = type[DetectionParameters]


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
        Minimum-eigenvalue corner response. Corners only.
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

        This is the method's default family, not necessarily the one a given
        configuration produces: ``AkazeParameters.descriptor_type`` selects between
        binary and real-valued descriptors, and ``AKAZE`` is reported as ``BINARY``
        here. Read ``DetectionResult.descriptor_kind``, which reflects the block that
        was actually computed, when configuring a matcher from a detection.

        Returns
        -------
        DescriptorKind
            Family of the descriptors this method returns by default.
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

        BRIEF needs no scale or orientation from the detector, so it can describe the
        keypoints of any corner or blob detector that OpenCV drives through
        ``cv2.Feature2D``. It also stands in for a binary descriptor the method computes
        itself, which is a way to compare ORB's or BRISK's keypoints under a descriptor
        neither of them chose. The float-descriptor methods are excluded: their
        descriptors are the reason to select them.

        Returns
        -------
        bool
            ``True`` for FAST, AGAST, MSER and SimpleBlob, which produce no descriptors,
            and for ORB and BRISK, whose binary descriptors BRIEF can replace.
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

        Every method has its own class, so the options it accepts are the options its
        OpenCV backend accepts. Instantiate the returned class and call
        ``build_detector`` on it.

        Returns
        -------
        ParameterClass
            Subclass of ``DetectionParameters`` named after this method.
        """
        from . import parameters

        classes: dict[DetectionMethod, ParameterClass] = {
            DetectionMethod.SIFT: parameters.SiftParameters,
            DetectionMethod.ORB: parameters.OrbParameters,
            DetectionMethod.BRISK: parameters.BriskParameters,
            DetectionMethod.AKAZE: parameters.AkazeParameters,
            DetectionMethod.KAZE: parameters.KazeParameters,
            DetectionMethod.FAST: parameters.FastParameters,
            DetectionMethod.AGAST: parameters.AgastParameters,
            DetectionMethod.MSER: parameters.MserParameters,
            DetectionMethod.SIMPLE_BLOB: parameters.SimpleBlobParameters,
            DetectionMethod.HARRIS: parameters.HarrisParameters,
            DetectionMethod.SHI_TOMASI: parameters.ShiTomasiParameters,
        }
        return classes[self]
