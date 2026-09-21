from __future__ import annotations

from dataclasses import dataclass

from ...type_alias import Float32Array


@dataclass(frozen=True, eq=False)
class FlowCartesian:
    """
    A dense flow field split into its two displacement channels.

    ``DenseFlowResult`` stores one interleaved ``(H, W, 2)`` block, so a single channel
    of it is a strided view. OpenCV copies such a view on every call, which is why the
    two channels are split off as contiguous blocks and carried together: the split is
    made once and every polar quantity reads the same pair.

    This is the rectangular counterpart of :class:`FlowPolar`, holding the same field.

    Attributes
    ----------
    horizontal : Float32Array
        Horizontal displacement per pixel, with shape ``(H, W)``.
    vertical : Float32Array
        Vertical displacement per pixel, with shape ``(H, W)``.
    """

    horizontal: Float32Array
    vertical: Float32Array
