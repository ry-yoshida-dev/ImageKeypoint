from __future__ import annotations

from dataclasses import dataclass

from parameter_validator import ParameterValidator

from ..parameter import FlowParameters


@dataclass(frozen=True)
class FarnebackParameters(FlowParameters):
    """
    Configuration of the Farneback dense optical flow algorithm.

    Attributes
    ----------
    pyramid_scale : float
        Ratio between consecutive pyramid levels, in ``(0, 1)``.
    level_count : int
        Number of pyramid levels, including the original frame.
    window_size : int
        Averaging window side length. Larger values tolerate faster motion and more
        noise but blur the field.
    iteration_count : int
        Refinement iterations per pyramid level.
    polynomial_size : int
        Neighbourhood side length used to fit the local polynomial.
    polynomial_sigma : float
        Standard deviation of the Gaussian weighting that fit.
    is_gaussian_window_used : bool
        Whether to weight the averaging window by a Gaussian instead of a box filter.
        More accurate, and slower.
    """

    pyramid_scale: float = 0.5
    level_count: int = 3
    window_size: int = 15
    iteration_count: int = 3
    polynomial_size: int = 5
    polynomial_sigma: float = 1.2
    is_gaussian_window_used: bool = False

    def __post_init__(self) -> None:
        super().__post_init__()
        ParameterValidator.require_open_unit_interval(pyramid_scale=self.pyramid_scale)
        ParameterValidator.require_integers(
            level_count=self.level_count,
            window_size=self.window_size,
            iteration_count=self.iteration_count,
            polynomial_size=self.polynomial_size,
        )
        ParameterValidator.require_finite_numbers(polynomial_sigma=self.polynomial_sigma)
        ParameterValidator.require_booleans(is_gaussian_window_used=self.is_gaussian_window_used)
        if self.level_count < 1:
            raise ValueError(f"level_count must be at least 1, got {self.level_count}")
        if self.window_size < 1:
            raise ValueError(f"window_size must be at least 1, got {self.window_size}")
        if self.iteration_count < 1:
            raise ValueError(f"iteration_count must be at least 1, got {self.iteration_count}")
        if self.polynomial_size < 1:
            raise ValueError(f"polynomial_size must be at least 1, got {self.polynomial_size}")
        if self.polynomial_sigma <= 0.0:
            raise ValueError(f"polynomial_sigma must be positive, got {self.polynomial_sigma}")
