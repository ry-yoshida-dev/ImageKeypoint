from __future__ import annotations

from dataclasses import dataclass, field

from ..image_processing import ImageScaler, Interpolation


@dataclass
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
    image_scaler : ImageScaler
        Built during initialisation from ``scale_factor`` and ``interpolation``.
    """

    scale_factor: float = 1.0
    interpolation: Interpolation = Interpolation.LINEAR
    image_scaler: ImageScaler = field(init=False)

    def __post_init__(self) -> None:
        self.image_scaler = ImageScaler(
            scale_factor=self.scale_factor,
            interpolation=self.interpolation,
        )
