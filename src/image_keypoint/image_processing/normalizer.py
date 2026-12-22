from __future__ import annotations

import numpy as np
import numpy.typing as npt
from array_type import Float32Array, UInt8Array

from ..type_alias import ImageArray


class ArrayNormalizer:
    """
    Conversions applied at the OpenCV boundary.

    OpenCV's Python bindings describe their return values loosely, as an array of some
    integer or floating dtype. Passing such a value straight into this package's
    precisely typed arrays would either lose that precision or need a cast that asserts
    something the compiler cannot check.

    These methods convert instead of asserting. The dtype is what it claims to be after
    the call, and a value that already has the right dtype and layout passes through
    without a copy.
    """

    @staticmethod
    def to_image(value: npt.ArrayLike) -> ImageArray:
        """
        Normalise a value to an 8-bit image array.

        Parameters
        ----------
        value : npt.ArrayLike
            Array-like returned by an OpenCV image operation.

        Returns
        -------
        ImageArray
            Contiguous ``uint8`` array.
        """
        return ArrayNormalizer.to_uint8(value)

    @staticmethod
    def to_uint8(value: npt.ArrayLike) -> UInt8Array:
        """
        Normalise a value to an 8-bit unsigned array.

        Parameters
        ----------
        value : npt.ArrayLike
            Array-like to convert.

        Returns
        -------
        UInt8Array
            Contiguous ``uint8`` array.
        """
        return np.ascontiguousarray(value, dtype=np.uint8)

    @staticmethod
    def to_float32(value: npt.ArrayLike) -> Float32Array:
        """
        Normalise a value to a 32-bit float array.

        Parameters
        ----------
        value : npt.ArrayLike
            Array-like returned by an OpenCV numeric operation.

        Returns
        -------
        Float32Array
            Contiguous ``float32`` array.
        """
        return np.ascontiguousarray(value, dtype=np.float32)
