from __future__ import annotations

from dataclasses import dataclass

from parameter_validator import ParameterValidator

from ....feature2d import BackendArguments, Feature2DParameters
from ....method import DetectionMethod
from .diffusivity import Diffusivity


@dataclass(frozen=True)
class KazeParameters(Feature2DParameters, method=DetectionMethod.KAZE):
    """
    Configuration of the KAZE detector and descriptor.

    Attributes
    ----------
    is_extended : bool
        Whether to extract the extended 128-element descriptor instead of the 64-element
        one.
    is_upright : bool
        Whether to skip orientation estimation. Faster, but gives up rotation
        invariance.
    threshold : float
        Detector response a keypoint must reach. Lower values detect more keypoints.
    octave_count : int
        Maximum octave evolution of the image.
    octave_layer_count : int
        Number of sublevels per scale level.
    diffusivity : Diffusivity
        Conductance function driving the nonlinear scale space.
    """

    is_extended: bool = False
    is_upright: bool = False
    threshold: float = 0.001
    octave_count: int = 4
    octave_layer_count: int = 4
    diffusivity: Diffusivity = Diffusivity.PM_G2

    def __post_init__(self) -> None:
        super().__post_init__()
        ParameterValidator.require_booleans(
            is_extended=self.is_extended,
            is_upright=self.is_upright,
        )
        ParameterValidator.require_integers(
            octave_count=self.octave_count,
            octave_layer_count=self.octave_layer_count,
        )
        ParameterValidator.require_finite_numbers(threshold=self.threshold)
        ParameterValidator.require_instances(Diffusivity, diffusivity=self.diffusivity)
        if self.threshold <= 0.0:
            raise ValueError(f"threshold must be positive, got {self.threshold}")
        if self.octave_count <= 0:
            raise ValueError(f"octave_count must be positive, got {self.octave_count}")
        if self.octave_layer_count <= 0:
            raise ValueError(f"octave_layer_count must be positive, got {self.octave_layer_count}")

    def backend_arguments(self) -> BackendArguments:
        """
        Keyword arguments for ``cv2.KAZE_create``.

        Returns
        -------
        BackendArguments
            Arguments named as the OpenCV factory declares them.
        """
        return {
            "extended": self.is_extended,
            "upright": self.is_upright,
            "threshold": self.threshold,
            "nOctaves": self.octave_count,
            "nOctaveLayers": self.octave_layer_count,
            "diffusivity": self.diffusivity.cv2_flag,
        }
