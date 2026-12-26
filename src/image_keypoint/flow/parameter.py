from __future__ import annotations

from dataclasses import dataclass

from parameter_validator import ParameterValidator

from ..image_processing import ImageScaler, Interpolation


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
    interpolation: Interpolation = Interpolation.LINEAR

    def __post_init__(self) -> None:
        ParameterValidator.require_finite_numbers(scale_factor=self.scale_factor)
        ParameterValidator.require_instances(Interpolation, interpolation=self.interpolation)
        if self.scale_factor <= 0.0:
            raise ValueError(f"scale_factor must be positive, got {self.scale_factor}")

    @property
    def image_scaler(self) -> ImageScaler:
        """
        Scaler mapping between input and working resolution.

        Derived from ``scale_factor`` and ``interpolation`` on every read rather than
        built once, so that it cannot be left describing settings the instance no longer
        holds.

        Returns
        -------
        ImageScaler
            Scaler for this configuration.
        """
        return ImageScaler(
            scale_factor=self.scale_factor,
            interpolation=self.interpolation,
        )
