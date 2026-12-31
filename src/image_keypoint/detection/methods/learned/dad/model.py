from __future__ import annotations

from enum import Enum


class DadModel(Enum):
    """
    Published DaD weights.

    Attributes
    ----------
    DAD : DadModel
        Distilled from the two below, so it finds what either does. The one LoMa uses.
    LIGHT : DadModel
        The detector that specialised in light keypoints during training.
    DARK : DadModel
        The detector that specialised in dark keypoints during training.
    """

    DAD = "dad"
    LIGHT = "dad_light"
    DARK = "dad_dark"
