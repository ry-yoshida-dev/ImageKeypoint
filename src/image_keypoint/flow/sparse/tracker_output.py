from __future__ import annotations

from dataclasses import dataclass

from ...type_alias import Float32Array, UInt8Array


@dataclass(frozen=True, eq=False)
class TrackerOutput:
    """
    The three-part output of an OpenCV sparse tracker, with settled dtypes.

    OpenCV returns positions, a status flag and an error per keypoint as a bare triple
    of loosely typed arrays. This holds the same three pieces named and normalised,
    which is what :class:`SparseFlowResult` is then built from.

    Attributes
    ----------
    target_coordinates : Float32Array
        Estimated positions in the second frame, with shape ``(N, 2)`` or ``(N, 1, 2)``.
    status : UInt8Array
        Non-zero where the tracker succeeded, with ``N`` entries.
    errors : Float32Array
        Tracking error per keypoint, with ``N`` entries.
    """

    target_coordinates: Float32Array
    status: UInt8Array
    errors: Float32Array
