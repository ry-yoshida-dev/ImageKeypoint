from __future__ import annotations

import numpy as np
from array_type import BoolArray, IndexArray, Int32Array
from numpy.typing import NDArray

type ImageArray = NDArray[np.uint8]
type MaskArray = NDArray[np.uint8] | NDArray[np.bool_]
type DescriptorArray = NDArray[np.uint8] | NDArray[np.float32]
type Selector = Int32Array | IndexArray | BoolArray
type ColorBGR = tuple[int, int, int]

__all__ = [
    "ColorBGR",
    "DescriptorArray",
    "ImageArray",
    "MaskArray",
    "Selector",
]
