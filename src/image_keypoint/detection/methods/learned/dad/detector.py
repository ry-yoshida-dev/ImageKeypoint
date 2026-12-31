from __future__ import annotations

from dataclasses import dataclass, field
from typing import ClassVar

from .....learned import WeightsLoader
from .....type_alias import ImageArray
from ..detector import LearnedDetector
from ..features import NetworkFeatures
from ..network_input import NetworkInput
from ..score_map import ScoreMap
from .descriptor.describer import DedodeDescriber
from .network import DadNetwork
from .parameter import DadParameters
from .weights import DAD_CATALOG


@dataclass(repr=False, eq=False)
class DadDetector(LearnedDetector[DadParameters]):
    """
    Distinct keypoints between pixels, optionally described by DeDoDe.

    Attributes
    ----------
    network : DadNetwork
        The detection network, loaded during initialisation.
    describer : DedodeDescriber | None
        The descriptor network, or ``None`` when no descriptor is configured.
    """

    SIZE_DIVISOR: ClassVar[int] = 8
    REFINEMENT_TEMPERATURE: ClassVar[float] = 0.5
    network: DadNetwork = field(init=False)
    describer: DedodeDescriber | None = field(init=False)

    def __post_init__(self) -> None:
        super().__post_init__()
        self.network = DadNetwork()
        _ = self.network.load_state_dict(
            WeightsLoader().load(
                DAD_CATALOG.get(self.parameters.model.value), self.parameters.weights_path
            )
        )
        self.placement.prepare_model(self.network)
        descriptor = self.parameters.descriptor
        self.describer = (
            None
            if descriptor is None
            else DedodeDescriber(
                model=descriptor,
                input_size=self.parameters.descriptor_input_size,
                placement=self.placement,
            )
        )

    def _network_shape(self, height: int, width: int) -> tuple[int, int]:
        """
        Choose the size the image is resized to, rounded down to whole coarse cells.

        Parameters
        ----------
        height : int
            Height of the working image.
        width : int
            Width of the working image.

        Returns
        -------
        tuple[int, int]
            ``(height, width)``, both multiples of ``SIZE_DIVISOR``.
        """
        long_side = self.parameters.input_long_side
        scale = 1.0 if long_side is None else long_side / max(height, width)
        divisor = self.SIZE_DIVISOR
        return (
            max(divisor, int(height * scale) // divisor * divisor),
            max(divisor, int(width * scale) // divisor * divisor),
        )

    def _extract(self, network_input: NetworkInput, image: ImageArray) -> NetworkFeatures:
        """
        Run the networks.

        Parameters
        ----------
        network_input : NetworkInput
            Resized image and mask.
        image : ImageArray
            Working image, which the descriptor network reads at its own size.

        Returns
        -------
        NetworkFeatures
            Keypoints and their probabilities, which sum to one over the image, with
            descriptors when a descriptor is configured.
        """
        logit_map = ScoreMap(self.network(network_input.pixels))
        probabilities = logit_map.scores.flatten().softmax(dim=0)
        radius = self.parameters.suppression_radius
        is_candidate = logit_map.local_maxima(radius)
        if network_input.is_allowed is not None:
            is_candidate &= network_input.is_allowed
        indices = logit_map.strongest(is_candidate, self.parameters.feature_count)
        coordinates = logit_map.coordinates(indices) + logit_map.refined_offsets(
            indices, radius, self.REFINEMENT_TEMPERATURE
        )
        height, width = network_input.shape
        relative = (coordinates + 0.5) / coordinates.new_tensor([width, height])
        return NetworkFeatures(
            coordinates=coordinates,
            scores=probabilities[indices],
            descriptors=None
            if self.describer is None
            else self.describer.describe(image, relative),
        )
