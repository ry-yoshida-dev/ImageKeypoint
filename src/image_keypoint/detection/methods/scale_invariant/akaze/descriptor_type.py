from __future__ import annotations

from enum import Enum

from .....descriptor import DescriptorKind
from ....feature2d import OpenCVNamespace


class AkazeDescriptorType(Enum):
    """
    Descriptor AKAZE extracts at each keypoint.

    The upright variants skip orientation estimation, which is faster and more stable
    when the camera is known not to roll.

    Attributes
    ----------
    MLDB : AkazeDescriptorType
        Modified local difference binary. OpenCV's default, and binary.
    MLDB_UPRIGHT : AkazeDescriptorType
        MLDB without orientation estimation. Binary.
    KAZE : AkazeDescriptorType
        The real-valued KAZE descriptor. Float.
    KAZE_UPRIGHT : AkazeDescriptorType
        The KAZE descriptor without orientation estimation. Float.
    """

    MLDB = "mldb"
    MLDB_UPRIGHT = "mldb_upright"
    KAZE = "kaze"
    KAZE_UPRIGHT = "kaze_upright"

    @property
    def descriptor_kind(self) -> DescriptorKind:
        """
        Descriptor family this type produces.

        Returns
        -------
        DescriptorKind
            ``BINARY`` for the MLDB variants, ``FLOAT`` for the KAZE variants.
        """
        match self:
            case AkazeDescriptorType.MLDB | AkazeDescriptorType.MLDB_UPRIGHT:
                return DescriptorKind.BINARY
            case AkazeDescriptorType.KAZE | AkazeDescriptorType.KAZE_UPRIGHT:
                return DescriptorKind.FLOAT

    @property
    def is_rotation_invariant(self) -> bool:
        """
        Whether this type estimates a keypoint orientation.

        Returns
        -------
        bool
            ``False`` for the upright variants.
        """
        return self in (AkazeDescriptorType.MLDB, AkazeDescriptorType.KAZE)

    @property
    def cv2_flag(self) -> int:
        """
        OpenCV constant for this descriptor type.

        Returns
        -------
        int
            Value for the ``descriptor_type`` argument of ``cv2.AKAZE_create``.
        """
        match self:
            case AkazeDescriptorType.MLDB:
                return OpenCVNamespace.constant("AKAZE_DESCRIPTOR_MLDB", "AKAZE MLDB descriptor")
            case AkazeDescriptorType.MLDB_UPRIGHT:
                return OpenCVNamespace.constant(
                    "AKAZE_DESCRIPTOR_MLDB_UPRIGHT", "AKAZE upright MLDB descriptor"
                )
            case AkazeDescriptorType.KAZE:
                return OpenCVNamespace.constant("AKAZE_DESCRIPTOR_KAZE", "AKAZE KAZE descriptor")
            case AkazeDescriptorType.KAZE_UPRIGHT:
                return OpenCVNamespace.constant(
                    "AKAZE_DESCRIPTOR_KAZE_UPRIGHT", "AKAZE upright KAZE descriptor"
                )
