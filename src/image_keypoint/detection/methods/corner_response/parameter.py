from __future__ import annotations

from dataclasses import dataclass

from parameter_validator import ParameterValidator

from ...parameter import DetectionParameters


@dataclass(frozen=True)
class CornerResponseParameters(DetectionParameters):
    """
    Settings shared by the detectors that score every pixel and then threshold.

    Harris and Shi-Tomasi both produce a dense corner response map, from which this
    package extracts keypoints itself. That is what lets them report a real
    ``responses`` column, so ``max_keypoints``, ``top_by_response`` and
    ``sorted_by_response`` all mean something for them.

    Attributes
    ----------
    block_size : int
        Side length of the window the local autocorrelation matrix is summed over.
    aperture_size : int
        Sobel aperture used for the image derivatives. A small odd number; larger values
        are more tolerant of noise.
    response_threshold : float
        Fraction of the strongest response a pixel must reach to be kept, in ``(0, 1)``.
    is_non_max_suppressed : bool
        Whether to keep only local response maxima. Without it a single corner yields a
        cluster of adjacent pixels.
    non_max_window_size : int
        Side length of the neighbourhood a kept pixel must dominate, which also sets the
        smallest spacing between two reported corners. Ignored when
        ``is_non_max_suppressed`` is ``False``.
    """

    block_size: int = 3
    aperture_size: int = 3
    response_threshold: float = 0.01
    is_non_max_suppressed: bool = True
    non_max_window_size: int = 3

    def __post_init__(self) -> None:
        super().__post_init__()
        ParameterValidator.require_integers(
            block_size=self.block_size,
            aperture_size=self.aperture_size,
            non_max_window_size=self.non_max_window_size,
        )
        ParameterValidator.require_booleans(is_non_max_suppressed=self.is_non_max_suppressed)
        ParameterValidator.require_open_unit_interval(response_threshold=self.response_threshold)
        if self.block_size <= 0:
            raise ValueError(f"block_size must be positive, got {self.block_size}")
        if self.aperture_size <= 0 or self.aperture_size % 2 == 0:
            raise ValueError(
                f"aperture_size must be a positive odd number, got {self.aperture_size}"
            )
        if self.non_max_window_size <= 0 or self.non_max_window_size % 2 == 0:
            raise ValueError(
                f"non_max_window_size must be a positive odd number, got {self.non_max_window_size}"
            )
