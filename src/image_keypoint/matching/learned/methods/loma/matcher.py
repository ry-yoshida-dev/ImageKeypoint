from __future__ import annotations

from dataclasses import dataclass, field

import torch

from .....weights import LomaWeights, WeightsLoader
from ...image_features import ImageFeatures
from ...matcher import LearnedMatcher
from ...network import MutualMatches
from .network import LomaNetwork
from .parameter import LomaParameters


@dataclass(repr=False, eq=False)
class LomaMatcher(LearnedMatcher[LomaParameters]):
    """
    LoMa over DaD keypoints with DeDoDe descriptors.

    Attributes
    ----------
    network : LomaNetwork
        The network, loaded during initialisation.
    """

    network: LomaNetwork = field(init=False)

    def __post_init__(self) -> None:
        super().__post_init__()
        self.network = LomaNetwork(self.parameters.model)
        _ = self.network.load_state_dict(self._load_weights())
        self.placement.prepare_model(self.network)

    def _load_weights(self) -> dict[str, torch.Tensor]:
        """
        Read the matcher's own parameters.

        Returns
        -------
        dict[str, torch.Tensor]
            Parameters without those of the detector, the descriptor and the assignments
            after the earlier layers, which only training uses.
        """
        state = WeightsLoader().load(
            LomaWeights.CATALOG.get(self.parameters.model.value), self.parameters.weights_path
        )
        last_assignment = f"log_assignment.{LomaNetwork.LAYER_COUNT - 1}."
        return {
            name.replace(last_assignment, "assignment."): value
            for name, value in state.items()
            if not name.startswith(("_detector.", "_descriptor.", "log_assignment."))
            or name.startswith(last_assignment)
        }

    def _match_features(self, query: ImageFeatures, gallery: ImageFeatures) -> MutualMatches:
        """
        Run the network.

        Parameters
        ----------
        query : ImageFeatures
            Keypoints of the query image.
        gallery : ImageFeatures
            Keypoints of the gallery image.

        Returns
        -------
        MutualMatches
            Matches above ``parameters.confidence_threshold``.
        """
        probabilities: torch.Tensor = self.network(
            query.descriptors,
            gallery.descriptors,
            self._positions(query),
            self._positions(gallery),
        )
        return MutualMatches.from_probabilities(probabilities, self.parameters.confidence_threshold)

    def _positions(self, features: ImageFeatures) -> torch.Tensor:
        positions = features.coordinates / features.size * 2 - 1
        return positions.to(self.placement.dtype)
