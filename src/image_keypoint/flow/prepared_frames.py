from __future__ import annotations

from dataclasses import dataclass

from ..type_alias import ImageArray


@dataclass(frozen=True, eq=False)
class PreparedFrames:
    """
    A validated frame pair at the working resolution.

    Every processor needs the same preparation — validate the pair, scale both frames —
    but what it then does with the result differs enough that they do not share a
    ``run``. This carries the shared part between the two.

    The frames keep their input channel layout. Converting it is the backend's own step,
    because RLOF wants the same frame both in colour and in grayscale and would
    otherwise derive one layout from the other.

    No mask is carried. Neither backend can restrict its computation to a region:
    Farneback estimates a displacement for every pixel, and sparse tracking follows the
    points it is given. A mask therefore acts on the keypoints, at the input resolution,
    which is where ``SparseFlowProcessor`` applies it.

    Attributes
    ----------
    source : ImageArray
        First frame at working resolution, in its input channel layout.
    target : ImageArray
        Second frame at working resolution, in its input channel layout.
    original_height : int
        Height of the input frames in pixels.
    original_width : int
        Width of the input frames in pixels.
    """

    source: ImageArray
    target: ImageArray
    original_height: int
    original_width: int
