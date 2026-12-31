from __future__ import annotations

from abc import ABC
from dataclasses import dataclass

from inference_engine import Device, Precision
from parameter_validator import ParameterValidator

from ...parameter import DetectionParameters


@dataclass(frozen=True)
class LearnedDetectionParameters(DetectionParameters, ABC):
    """
    Settings every learned detector shares.

    Building a detector downloads its weights on first use and loads the network, so build
    it once and call it for every image.

    Attributes
    ----------
    feature_count : int
        Number of keypoints the network is asked for, the highest scores first. Pixels
        outside the mask do not count.
    input_long_side : int | None
        Length in pixels the longer image side is resized to for the network, keeping the
        aspect ratio, or ``None`` for the size of the working image. The networks find
        details of a certain size in pixels, so this matters more than it does for a
        pyramid method. It applies after ``scale_factor``, which is best left at ``1.0``.
    device : Device
        Device the network runs on. ``AUTO`` takes CUDA, then MPS, then the CPU.
    precision : Precision
        Floating-point type of the network.
    weights_path : str | None
        Local file of the same layout as the published weights, read instead of them, or
        ``None``.
    """

    feature_count: int = 2048
    input_long_side: int | None = 1024
    device: Device = Device.AUTO
    precision: Precision = Precision.FLOAT32
    weights_path: str | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        ParameterValidator.require_integers(
            feature_count=self.feature_count, input_long_side=self.input_long_side
        )
        ParameterValidator.require_instances(Device, device=self.device)
        ParameterValidator.require_instances(Precision, precision=self.precision)
        if self.feature_count <= 0:
            raise ValueError(f"feature_count must be positive, got {self.feature_count}")
        if self.input_long_side is not None and self.input_long_side < 32:
            raise ValueError(f"input_long_side must be at least 32, got {self.input_long_side}")
        if self.weights_path is not None and not self.weights_path.strip():
            raise ValueError("weights_path must not be blank; use None for the published weights")
