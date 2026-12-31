from __future__ import annotations

import re
from dataclasses import dataclass, field

import torch

from .....learned import WeightsLoader
from ...image_features import ImageFeatures
from ...matcher import LearnedMatcher
from ...network import MutualMatches
from .network import LightGlueNetwork
from .parameter import LightGlueParameters
from .weights import LIGHT_GLUE_CATALOG


@dataclass(repr=False, eq=False)
class LightGlueMatcher(LearnedMatcher[LightGlueParameters]):
    """
    LightGlue over ALIKED, DISK or SIFT keypoints.

    Attributes
    ----------
    network : LightGlueNetwork
        The network, loaded during initialisation.
    """

    network: LightGlueNetwork = field(init=False)

    def __post_init__(self) -> None:
        super().__post_init__()
        model = self.parameters.model
        self.network = LightGlueNetwork(
            self.parameters.descriptor_dimension,
            position_dimension=4 if model.is_scale_and_orientation_used else 2,
            stopping_confidence=self.parameters.stopping_confidence,
            pruning_confidence=self.parameters.pruning_confidence,
        )
        _ = self.network.load_state_dict(self._load_weights())
        self.placement.prepare_model(self.network)

    def _load_weights(self) -> dict[str, torch.Tensor]:
        """
        Read the parameters under the names of the network.

        Returns
        -------
        dict[str, torch.Tensor]
            Parameters. The files name attention before its layer, as in
            ``self_attn.0`` for ``transformers.0.self_attn``.
        """
        state = WeightsLoader().load(
            LIGHT_GLUE_CATALOG.get(self.parameters.model.value), self.parameters.weights_path
        )
        return {
            re.sub(r"^(self_attn|cross_attn)\.(\d+)\.", r"transformers.\2.\1.", name): value
            for name, value in state.items()
            # Constants the network computes itself, and leftovers of training it never reads.
            if name != "confidence_thresholds"
            and re.fullmatch(r"log_assignment\.\d+\.r", name) is None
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
        matches: MutualMatches = self.network(
            query.descriptors,
            gallery.descriptors,
            self._positions(query),
            self._positions(gallery),
            self.parameters.confidence_threshold,
        )
        return matches

    def _positions(self, features: ImageFeatures) -> torch.Tensor:
        """
        Describe where the keypoints lie.

        Parameters
        ----------
        features : ImageFeatures
            Keypoints of one image.

        Returns
        -------
        torch.Tensor
            Positions from the image centre in halves of its longer side, followed by size
            and orientation when the weights use them.

        Raises
        ------
        ValueError
            If the weights use sizes, orientations or RootSIFT and the keypoints lack them.
        """
        positions = (features.coordinates - features.size / 2) / (features.size.max() / 2)
        if self.parameters.model.is_scale_and_orientation_used:
            self._validate_sift(features)
            positions = torch.cat((positions, features.scales_and_orientations), dim=-1)
        return positions.to(self.placement.dtype)

    @staticmethod
    def _validate_sift(features: ImageFeatures) -> None:
        """
        Check that SIFT keypoints are complete and their descriptors are RootSIFT.

        Parameters
        ----------
        features : ImageFeatures
            Keypoints of one image.

        Raises
        ------
        ValueError
            If they are not.
        """
        if not bool(features.scales_and_orientations.isfinite().all()):
            raise ValueError("SIFT keypoints need a size and an orientation for LightGlue")
        lengths = features.descriptors.float().square().sum(dim=-1).sqrt()
        if not bool(((lengths - 1.0).abs() < 0.1).all()):
            raise ValueError(
                "LightGlue was trained on RootSIFT: detect with SiftDescriptorNormalization.ROOT"
            )
