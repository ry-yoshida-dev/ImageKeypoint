from __future__ import annotations

from dataclasses import dataclass

from image_tools import FixedScaleResizer, Interpolation
from parameter_validator import ParameterValidator


@dataclass(frozen=True)
class FlowParameters:
    """
    Settings shared by every optical flow processor.

    Attributes
    ----------
    scale_factor : float
        Multiplier applied to both frames before computation. Flow is computed on the
        scaled working frames and mapped back to the input resolution, so a value below
        ``1.0`` trades precision for speed.
    interpolation : Interpolation
        Interpolation used when scaling frames and, for dense flow, when restoring the
        flow field.
    """

    scale_factor: float = 1.0
    interpolation: Interpolation = Interpolation.BILINEAR

    def __post_init__(self) -> None:
        ParameterValidator.require_finite_numbers(scale_factor=self.scale_factor)
        ParameterValidator.require_instances(Interpolation, interpolation=self.interpolation)
        if self.scale_factor <= 0.0:
            raise ValueError(f"scale_factor must be positive, got {self.scale_factor}")

    @property
    def image_resizer(self) -> FixedScaleResizer:
        """
        Resizer from the input to the working resolution.

        Returns
        -------
        FixedScaleResizer
            Resizer of ``scale_factor`` and ``interpolation``.
        """
        return FixedScaleResizer(scale=self.scale_factor, interpolation=self.interpolation)
