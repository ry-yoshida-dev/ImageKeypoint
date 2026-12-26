from __future__ import annotations

from dataclasses import dataclass

from parameter_validator import ParameterValidator

from ....feature2d import BackendArguments, Feature2DParameters
from ....method import DetectionMethod
from ..kaze.diffusivity import Diffusivity
from .descriptor_type import AkazeDescriptorType

FULL_DESCRIPTOR_SIZE = 0


@dataclass(frozen=True)
class AkazeParameters(Feature2DParameters, method=DetectionMethod.AKAZE):
    """
    Configuration of the AKAZE detector and descriptor.

    ``descriptor_type`` decides the descriptor family, so a matcher configured from
    ``DetectionMethod.AKAZE.descriptor_kind`` is wrong for the KAZE variants. Read
    ``AkazeDescriptorType.descriptor_kind``, or the result's own
    ``DetectionResult.descriptor_kind``, instead.

    Attributes
    ----------
    descriptor_type : AkazeDescriptorType
        Descriptor extracted at each keypoint.
    descriptor_size : int
        Descriptor length in bits. ``0`` uses the full size.
    descriptor_channel_count : int
        Number of channels the descriptor samples, 1, 2 or 3.
    threshold : float
        Detector response a keypoint must reach. Lower values detect more keypoints.
    octave_count : int
        Maximum octave evolution of the image.
    octave_layer_count : int
        Number of sublevels per scale level.
    diffusivity : Diffusivity
        Conductance function driving the nonlinear scale space.
    """

    descriptor_type: AkazeDescriptorType = AkazeDescriptorType.MLDB
    descriptor_size: int = FULL_DESCRIPTOR_SIZE
    descriptor_channel_count: int = 3
    threshold: float = 0.001
    octave_count: int = 4
    octave_layer_count: int = 4
    diffusivity: Diffusivity = Diffusivity.PM_G2

    def __post_init__(self) -> None:
        super().__post_init__()
        ParameterValidator.require_integers(
            descriptor_size=self.descriptor_size,
            descriptor_channel_count=self.descriptor_channel_count,
            octave_count=self.octave_count,
            octave_layer_count=self.octave_layer_count,
        )
        ParameterValidator.require_finite_numbers(threshold=self.threshold)
        ParameterValidator.require_instances(
            AkazeDescriptorType, descriptor_type=self.descriptor_type
        )
        ParameterValidator.require_instances(Diffusivity, diffusivity=self.diffusivity)
        if self.descriptor_size < 0:
            raise ValueError(f"descriptor_size must not be negative, got {self.descriptor_size}")
        if self.descriptor_channel_count not in (1, 2, 3):
            raise ValueError(
                f"descriptor_channel_count must be 1, 2 or 3, got {self.descriptor_channel_count}"
            )
        if self.threshold <= 0.0:
            raise ValueError(f"threshold must be positive, got {self.threshold}")
        if self.octave_count <= 0:
            raise ValueError(f"octave_count must be positive, got {self.octave_count}")
        if self.octave_layer_count <= 0:
            raise ValueError(f"octave_layer_count must be positive, got {self.octave_layer_count}")

    def backend_arguments(self) -> BackendArguments:
        """
        Keyword arguments for ``cv2.AKAZE_create``.

        Returns
        -------
        BackendArguments
            Arguments named as the OpenCV factory declares them.
        """
        return {
            "descriptor_type": self.descriptor_type.cv2_flag,
            "descriptor_size": self.descriptor_size,
            "descriptor_channels": self.descriptor_channel_count,
            "threshold": self.threshold,
            "nOctaves": self.octave_count,
            "nOctaveLayers": self.octave_layer_count,
            "diffusivity": self.diffusivity.cv2_flag,
        }
