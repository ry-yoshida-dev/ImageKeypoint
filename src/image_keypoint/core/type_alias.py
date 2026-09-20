from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

type Float32Array = NDArray[np.float32]
type Float64Array = NDArray[np.float64]
type Int32Array = NDArray[np.int32]
type IndexArray = NDArray[np.intp]
type UInt8Array = NDArray[np.uint8]
type BoolArray = NDArray[np.bool_]
type ImageArray = NDArray[np.uint8]
type MaskArray = NDArray[np.uint8] | NDArray[np.bool_]
type DescriptorArray = NDArray[np.uint8] | NDArray[np.float32]
type Selector = Int32Array | IndexArray | BoolArray
type ColorBGR = tuple[int, int, int]

__all__ = [
    "BoolArray",
    "ColorBGR",
    "DescriptorArray",
    "Float32Array",
    "Float64Array",
    "ImageArray",
    "IndexArray",
    "Int32Array",
    "MaskArray",
    "Selector",
    "UInt8Array",
]
