from __future__ import annotations

from dataclasses import dataclass

from ...type_alias import Float32Array


@dataclass(frozen=True, eq=False)
class FlowPolar:
    """
    A dense flow field expressed as length and direction per pixel.

    The two quantities come from the same ``arctan2`` and ``hypot`` pass over the field,
    which is why they are returned together: anything that renders or thresholds a flow
    field wants both, and computing them separately walks the field twice.

    Attributes
    ----------
    magnitudes : Float32Array
        Displacement length per pixel, with shape ``(H, W)``.
    angles : Float32Array
        Displacement direction per pixel, with shape ``(H, W)``, in degrees in
        ``[0, 360)`` measured counterclockwise from the positive horizontal axis.
    """

    magnitudes: Float32Array
    angles: Float32Array
