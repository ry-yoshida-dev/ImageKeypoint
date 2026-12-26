from __future__ import annotations

from dataclasses import dataclass

from parameter_validator import ParameterValidator

CHANNEL_MAX = 255


@dataclass(frozen=True)
class Color:
    """
    An 8-bit colour, named by its channels so that their order cannot be confused.

    OpenCV draws in blue-green-red order; :meth:`to_bgr` gives that order at the call.

    Attributes
    ----------
    red : int
        Red intensity in ``[0, 255]``.
    green : int
        Green intensity in ``[0, 255]``.
    blue : int
        Blue intensity in ``[0, 255]``.
    """

    red: int
    green: int
    blue: int

    def __post_init__(self) -> None:
        ParameterValidator.require_integers(red=self.red, green=self.green, blue=self.blue)
        for name, value in (("red", self.red), ("green", self.green), ("blue", self.blue)):
            if not 0 <= value <= CHANNEL_MAX:
                raise ValueError(f"{name} must lie in [0, {CHANNEL_MAX}], got {value}")

    def to_bgr(self) -> tuple[int, int, int]:
        """
        Return the channels in the blue-green-red order OpenCV draws in.

        Returns
        -------
        tuple[int, int, int]
            ``(blue, green, red)``.
        """
        return (self.blue, self.green, self.red)
