from __future__ import annotations

from dataclasses import dataclass, field

import torch.nn.functional as F

from .....type_alias import ImageArray
from .....weights import WeightsLoader
from ..detector import LearnedDetector
from ..features import NetworkFeatures
from ..network_input import NetworkInput
from ..score_map import ScoreMap
from .network import DiskNetwork
from .parameter import DiskParameters
from .weights import DISK_CATALOG


@dataclass(repr=False, eq=False)
class DiskDetector(LearnedDetector[DiskParameters]):
    """
    Keypoints and descriptors from the two outputs of one U-Net.

    Attributes
    ----------
    network : DiskNetwork
        The network, loaded during initialisation.
    """

    network: DiskNetwork = field(init=False)

    def __post_init__(self) -> None:
        super().__post_init__()
        self.network = DiskNetwork()
        _ = self.network.load_state_dict(
            WeightsLoader().load(
                DISK_CATALOG.get(self.parameters.model.value),
                self.parameters.weights_path,
                state_key="extractor",
                prefix="unet.",
                is_legacy_format_allowed=True,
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
            Keypoints on whole pixels, their logits, and descriptors of unit length.
        """
        scores, dense_descriptors = self.network(network_input.pixels)
        score_map = ScoreMap(scores.float())
        is_candidate = score_map.local_maxima(self.parameters.suppression_radius)
        is_candidate &= score_map.scores > self.parameters.detection_threshold
        if network_input.is_allowed is not None:
            is_candidate &= network_input.is_allowed
        indices = score_map.strongest(is_candidate, self.parameters.feature_count)
        descriptors = dense_descriptors.flatten(start_dim=1)[:, indices].T.float()
        return NetworkFeatures(
            coordinates=score_map.coordinates(indices),
            scores=score_map.scores.flatten()[indices],
            descriptors=F.normalize(descriptors, dim=-1),
        )
