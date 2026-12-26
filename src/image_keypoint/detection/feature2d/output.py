from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import cv2

from ...type_alias import DescriptorArray


@dataclass(frozen=True, eq=False)
class Feature2DOutput:
    """
    The raw output of one ``cv2.Feature2D`` call, with the descriptor dtype settled.

    ``detect`` reports keypoints alone and ``detectAndCompute`` reports them with a
    descriptor block, so the two differ only in whether :attr:`descriptors` is present.
    Carrying both together lets the caller take either path without branching on the
    shape of what came back.

    The keypoints are still OpenCV's own objects; they are converted to a
    ``KeypointArray`` once the descriptor step, BRIEF included, has settled which
    keypoints survive.

    Attributes
    ----------
    keypoints : Sequence[cv2.KeyPoint]
        Keypoints as OpenCV reported them.
    descriptors : DescriptorArray | None
        Descriptor rows aligned with ``keypoints``, or ``None`` when the call computed
        none.
    """

    keypoints: Sequence[cv2.KeyPoint]
    descriptors: DescriptorArray | None
