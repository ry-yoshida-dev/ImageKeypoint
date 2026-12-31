from __future__ import annotations

from dataclasses import dataclass, field
from typing import ClassVar

import torch
import torch.nn.functional as F

from .....learned import WeightsLoader
from .....type_alias import ImageArray
from ..detector import LearnedDetector
from ..features import NetworkFeatures
from ..network_input import NetworkInput
from ..score_map import ScoreMap
from .network import AlikedNetwork
from .parameter import AlikedParameters
from .weights import ALIKED_CATALOG


@dataclass(repr=False, eq=False)
class AlikedDetector(LearnedDetector[AlikedParameters]):
    """
    Keypoints between pixels, described from positions the network chooses around each.

    Attributes
    ----------
    network : AlikedNetwork
        The network, loaded during initialisation.
    """

    REFINEMENT_TEMPERATURE: ClassVar[float] = 0.1
    network: AlikedNetwork = field(init=False)

    def __post_init__(self) -> None:
        super().__post_init__()
        self.network = AlikedNetwork(self.parameters.model)
        _ = self.network.load_state_dict(
            WeightsLoader().load(
                ALIKED_CATALOG.get(self.parameters.model.value), self.parameters.weights_path
            )
        )
        self.placement.prepare_model(self.network)

    def _extract(self, network_input: NetworkInput, image: ImageArray) -> NetworkFeatures:
        """
        Run the network.

        Parameters
        ----------
        network_input : NetworkInput
            Resized image and mask.
        image : ImageArray
            Unused.

        Returns
        -------
        NetworkFeatures
            Keypoints, their scores in ``[0, 1]``, and descriptors of unit length.
        """
        scores, features = self.network(network_input.pixels)
        score_map = ScoreMap(scores.float())
        radius = self.parameters.suppression_radius
        is_candidate = self._peaks(score_map, radius)
        is_candidate &= score_map.scores > self.parameters.detection_threshold
        if network_input.is_allowed is not None:
            is_candidate &= network_input.is_allowed
        indices = score_map.strongest(is_candidate, self.parameters.feature_count)
        coordinates = score_map.coordinates(indices) + score_map.refined_offsets(
            indices, radius, self.REFINEMENT_TEMPERATURE
        )
        height, width = network_input.shape
        # Scores are read again at the refined positions, so their order can change a little.
        grid = coordinates / coordinates.new_tensor([width - 1, height - 1]) * 2 - 1
        refined_scores = F.grid_sample(
            score_map.scores[None, None], grid[None, None], mode="bilinear", align_corners=True
        )[0, 0, 0]
        order = refined_scores.argsort(descending=True)
        coordinates = coordinates[order]
        return NetworkFeatures(
            coordinates=coordinates,
            scores=refined_scores[order],
            descriptors=self.network.describe(features, coordinates),
        )

    @staticmethod
    def _peaks(score_map: ScoreMap, radius: int) -> torch.Tensor:
        """
        Mark local maxima, and the maxima among the pixels they do not suppress.

        Parameters
        ----------
        score_map : ScoreMap
            Scores of the pixels.
        radius : int
            Radius of the suppression, which also keeps keypoints away from the border.

        Returns
        -------
        torch.Tensor
            Boolean mask, shape ``(H, W)``.
        """
        scores = score_map.scores
        is_peak = score_map.local_maxima(radius)
        for _ in range(2):
            is_suppressed = ScoreMap.windowed_maximum(is_peak.float(), radius) > 0
            remaining = ScoreMap(scores.masked_fill(is_suppressed, 0.0))
            is_peak |= remaining.local_maxima(radius) & ~is_suppressed
        is_inside = torch.zeros_like(is_peak)
        is_inside[radius:-radius, radius:-radius] = True
        return is_peak & is_inside
