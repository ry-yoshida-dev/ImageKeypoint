from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class FlannParameters:
    """
    Index and search settings for the FLANN backend.

    Only the fields relevant to the chosen index type are used: ``trees`` for the
    randomised k-d trees built over real-valued descriptors, and ``table_count``,
    ``key_size`` and ``multi_probe_level`` for the hash tables built over binary ones.
    The index type itself follows from the descriptor kind and is not configurable.

    Attributes
    ----------
    trees : int
        Number of randomised k-d trees.
    checks : int
        Number of leaves visited per query. Higher values trade speed for recall.
    table_count : int
        Number of hash tables.
    key_size : int
        Hash key length in bits.
    multi_probe_level : int
        Number of neighbouring hash buckets probed per query.
    """

    trees: int = 5
    checks: int = 50
    table_count: int = 6
    key_size: int = 12
    multi_probe_level: int = 1
