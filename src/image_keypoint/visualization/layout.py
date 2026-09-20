from enum import Enum


class SideBySideLayout(Enum):
    """
    Arrangement of two images on a single canvas.

    Attributes
    ----------
    HORIZONTAL : SideBySideLayout
        Second image placed to the right of the first.
    VERTICAL : SideBySideLayout
        Second image placed below the first.
    """

    HORIZONTAL = "horizontal"
    VERTICAL = "vertical"
