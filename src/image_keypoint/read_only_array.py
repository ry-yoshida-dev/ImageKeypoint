from __future__ import annotations

import numpy as np


class ReadOnlyArray:
    """
    Read-only views of the arrays an immutable value type stores.

    The value types in this package normalise their columns with
    ``np.ascontiguousarray``, which returns the caller's own array untouched whenever
    its dtype and layout already fit. Storing that array directly makes ``frozen=True``
    a statement about the fields alone: the contents stay as writable as they were, so
    ``result.flow[0, 0] = 0`` quietly rewrites an object documented as immutable, and
    any cached quantity derived from it is then wrong.

    Taking a read-only view costs nothing — no data is copied — and closes that door.
    What it cannot close is the caller's own reference: whoever built the array can
    still write through it, and the value type will follow. Hand a value type an array
    and treat it as given away, or pass a copy.
    """

    @staticmethod
    def view[ArrayT: np.ndarray](values: ArrayT) -> ArrayT:
        """
        View an array so that it cannot be written through.

        Parameters
        ----------
        values : ArrayT
            Array to protect. Already read-only arrays are returned unchanged.

        Returns
        -------
        ArrayT
            View sharing ``values``' memory with writing disabled.
        """
        if not values.flags.writeable:
            return values
        view = values.view()
        view.flags.writeable = False
        return view
