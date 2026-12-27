from __future__ import annotations

import numpy as np
from array_type import Float32Array, IndexArray


class LowestValueSelector:
    """
    Takes the smallest values of a column without ordering the rest of it.

    Both ranked caps in this package — the strongest keypoints and the closest matches —
    want the same thing: the leading ``count`` rows of an ordering, with the remaining
    rows left alone. ``np.argpartition`` finds them in time linear in the column, after
    which only the selected rows are sorted.

    Partitioning alone gets the tie-breaking wrong. When the cut falls inside a run of
    equal values, ``np.argpartition`` keeps an arbitrary subset of that run, so a stable
    ordering of the rows it happens to return is still not the leading rows of a stable
    ordering of the column. The tied run is therefore reconstructed explicitly, which
    costs two more linear passes and keeps the result identical to a full stable sort.

    ``nan`` ranks above every real value and below nothing, exactly as ``np.sort``
    orders it, so a column that holds unknowns still yields the leading rows of its
    stable ordering rather than dropping them.
    """

    @staticmethod
    def lowest(values: Float32Array, count: int) -> IndexArray:
        """
        Rows holding the ``count`` smallest values.

        Parameters
        ----------
        values : Float32Array
            Column to rank, with shape ``(N,)``. Negate it to rank by descending value.
        count : int
            Number of rows to return. The result is shorter when fewer rows exist.

        Returns
        -------
        IndexArray
            At most ``count`` row indices, ordered by ascending value with ``nan`` last
            and ties broken towards the lower row index. Identical to
            ``np.argsort(values, kind="stable")[:count]``.
        """
        total = int(values.shape[0])
        if count <= 0 or total == 0:
            return np.empty(0, dtype=np.intp)
        if count >= total:
            candidates: IndexArray = np.arange(total, dtype=np.intp)
        else:
            candidates = LowestValueSelector._candidates(values, count)
        order: IndexArray = np.lexsort((candidates, values[candidates]))
        return candidates[order]

    @staticmethod
    def _candidates(values: Float32Array, count: int) -> IndexArray:
        """
        Rows holding the ``count`` smallest values, in no particular order.

        A ``nan`` cut-off means the cut fell inside the unknowns, which rank last, so
        fewer than ``count`` real values exist and every one of them is below it. The
        unknowns are then the tied run, and comparing against ``nan`` — false either
        way — would otherwise return neither.

        Parameters
        ----------
        values : Float32Array
            Column to rank, with shape ``(N,)``.
        count : int
            Number of rows to return, strictly fewer than ``N``.

        Returns
        -------
        IndexArray
            Exactly ``count`` row indices: every row below the cut-off value, filled up
            with the lowest-indexed rows that sit on it.
        """
        partitioned: IndexArray = np.argpartition(values, count - 1)[:count]
        cutoff = values[partitioned].max()
        if np.isnan(cutoff):
            is_unknown = np.isnan(values)
            is_below, is_tied = ~is_unknown, is_unknown
        else:
            is_below, is_tied = values < cutoff, values == cutoff
        below: IndexArray = np.flatnonzero(is_below)
        tied: IndexArray = np.flatnonzero(is_tied)
        return np.concatenate((below, tied[: count - below.shape[0]]))
