from __future__ import annotations

from dataclasses import dataclass
from typing import override

import numpy as np
from parameter_validator import ParameterValidator

from .....type_alias import DescriptorArray
from ....feature2d import BackendArguments, Feature2DParameters
from ....method import DetectionMethod
from .descriptor_normalization import SiftDescriptorNormalization

UNLIMITED_FEATURES = 0


@dataclass(frozen=True)
class SiftParameters(Feature2DParameters, method=DetectionMethod.SIFT):
    """
    Configuration of the SIFT detector and descriptor.

    Attributes
    ----------
    feature_count : int | None
        Number of best features to retain, ranked by local contrast. ``None`` retains
        every detection. Prefer this over ``max_keypoints``: SIFT applies it inside its
        own scale space, so the work saved is real rather than a post-hoc trim.
    octave_layer_count : int
        Number of layers per octave. Lowe's paper uses 3. The octave count itself
        follows from the image resolution.
    contrast_threshold : float
        Contrast a feature must reach to survive, which filters weak features out of
        near-uniform regions. Larger values keep fewer features.
    edge_threshold : float
        Ratio of principal curvatures above which a feature is rejected as an edge.
        Larger values keep more features.
    sigma : float
        Gaussian sigma applied to the image at octave zero. Lower it for images already
        captured with a soft lens.
    descriptor_normalization : SiftDescriptorNormalization
        How the descriptors are normalized: as OpenCV computes them, or as RootSIFT.
    """

    feature_count: int | None = None
    octave_layer_count: int = 3
    contrast_threshold: float = 0.04
    edge_threshold: float = 10.0
    sigma: float = 1.6
    descriptor_normalization: SiftDescriptorNormalization = SiftDescriptorNormalization.L2

    def __post_init__(self) -> None:
        super().__post_init__()
        ParameterValidator.require_integers(
            feature_count=self.feature_count,
            octave_layer_count=self.octave_layer_count,
        )
        ParameterValidator.require_finite_numbers(
            contrast_threshold=self.contrast_threshold,
            edge_threshold=self.edge_threshold,
            sigma=self.sigma,
        )
        ParameterValidator.require_instances(
            SiftDescriptorNormalization, descriptor_normalization=self.descriptor_normalization
        )
        if self.feature_count is not None and self.feature_count <= 0:
            raise ValueError(f"feature_count must be positive when set, got {self.feature_count}")
        if self.octave_layer_count <= 0:
            raise ValueError(f"octave_layer_count must be positive, got {self.octave_layer_count}")
        if self.contrast_threshold <= 0.0:
            raise ValueError(f"contrast_threshold must be positive, got {self.contrast_threshold}")
        if self.edge_threshold <= 0.0:
            raise ValueError(f"edge_threshold must be positive, got {self.edge_threshold}")
        if self.sigma <= 0.0:
            raise ValueError(f"sigma must be positive, got {self.sigma}")

    def backend_arguments(self) -> BackendArguments:
        """
        Keyword arguments for ``cv2.SIFT_create``.

        Returns
        -------
        BackendArguments
            Arguments named as the OpenCV factory declares them.
        """
        return {
            "nfeatures": UNLIMITED_FEATURES if self.feature_count is None else self.feature_count,
            "nOctaveLayers": self.octave_layer_count,
            "contrastThreshold": self.contrast_threshold,
            "edgeThreshold": self.edge_threshold,
            "sigma": self.sigma,
        }

    @override
    def transform_descriptors(self, descriptors: DescriptorArray) -> DescriptorArray:
        """
        Apply :attr:`descriptor_normalization` to the descriptors SIFT computed.

        Parameters
        ----------
        descriptors : DescriptorArray
            SIFT descriptors, real-valued, with shape ``(K, 128)``.

        Returns
        -------
        DescriptorArray
            The normalized descriptors, ``float32``.
        """
        return self.descriptor_normalization.apply(
            np.ascontiguousarray(descriptors, dtype=np.float32)
        )
