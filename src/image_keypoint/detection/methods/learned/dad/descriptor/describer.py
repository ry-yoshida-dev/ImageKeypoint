from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from inference_engine import TorchDevicePlacement

from ......type_alias import ImageArray
from ......weights import LomaWeights, WeightsLoader
from ...network_input import NetworkInput
from .model import DedodeModel
from .network import DedodeNetwork


@dataclass(repr=False, eq=False)
class DedodeDescriber:
    """
    Computes DeDoDe descriptors at given keypoints.

    Attributes
    ----------
    model : DedodeModel
        Published descriptor to run.
    input_size : int
        Side in pixels of the square the image is resized to.
    placement : TorchDevicePlacement
        Device and precision of the network.
    network : DedodeNetwork
        The network, loaded during initialisation.
    """

    model: DedodeModel
    input_size: int
    placement: TorchDevicePlacement
    network: DedodeNetwork = field(init=False)

    def __post_init__(self) -> None:
        self.network = DedodeNetwork(self.model)
        _ = self.network.load_state_dict(
            WeightsLoader().load(
                LomaWeights.CATALOG.get(self.model.weights_name),
                prefix=LomaWeights.DESCRIPTOR_PREFIX,
            )
        )
        self.placement.prepare_model(self.network)

    def describe(self, image: ImageArray, relative_coordinates: torch.Tensor) -> torch.Tensor:
        """
        Describe keypoints.

        Parameters
        ----------
        image : ImageArray
            Grayscale, BGR or BGRA image.
        relative_coordinates : torch.Tensor
            ``(x, y)`` divided by the image size, from ``0`` at the left and top edges to
            ``1`` at the right and bottom ones, shape ``(K, 2)``.

        Returns
        -------
        torch.Tensor
            Descriptors as the network gives them, not normalized, shape ``(K, D)``.
        """
        shape = (self.input_size, self.input_size)
        network_input = NetworkInput.from_image(image, None, shape, self.placement)
        dense: torch.Tensor = self.network(network_input.pixels)
        grid = relative_coordinates.to(dense.dtype) * 2 - 1
        sampled = F.grid_sample(dense, grid[None, None], mode="bilinear", align_corners=False)
        return sampled[0, :, 0].T
