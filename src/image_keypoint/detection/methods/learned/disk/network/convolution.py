from __future__ import annotations

from torch import nn


class GatedConvolution(nn.Sequential):
    """
    Instance normalization, a PReLU gate and a convolution, in that order.

    The third module holds no parameters; it keeps the numbering of the published weights.
    """

    def __init__(self, input_dimension: int, output_dimension: int, *, is_first: bool) -> None:
        """
        Build the layers.

        Parameters
        ----------
        input_dimension : int
            Channels of the input.
        output_dimension : int
            Channels of the output.
        is_first : bool
            Whether the input is the image, which is convolved without normalization or gate.
        """
        super().__init__(
            nn.Identity() if is_first else nn.InstanceNorm2d(input_dimension),
            nn.Identity() if is_first else nn.PReLU(input_dimension),
            nn.Identity(),
            nn.Conv2d(input_dimension, output_dimension, kernel_size=5, padding=2),
        )
