from __future__ import annotations

from dataclasses import dataclass

from parameter_validator import ParameterValidator

from ....feature2d import BackendArguments, Feature2DParameters
from ....method import DetectionMethod


@dataclass(frozen=True)
class MserParameters(Feature2DParameters, method=DetectionMethod.MSER):
    """
    Configuration of the MSER region detector.

    MSER reports region centres rather than descriptors. Set ``is_brief_applied`` to
    make them matchable.

    Attributes
    ----------
    delta : int
        Intensity step over which a region's size is compared with itself when testing
        for stability.
    min_area : int
        Smallest region area in pixels that survives pruning.
    max_area : int
        Largest region area in pixels that survives pruning.
    max_variation : float
        Largest allowed size variation between a region and its children.
    min_diversity : float
        Smallest allowed diversity from a parent region. Colour images only.
    max_evolution : int
        Number of evolution steps considered. Colour images only.
    area_threshold : float
        Area change at which the region is treated as new. Colour images only.
    min_margin : float
        Smallest allowed margin between a region and its neighbours. Colour images only.
    edge_blur_size : int
        Aperture of the blur applied to the edges. Colour images only.
    """

    delta: int = 5
    min_area: int = 60
    max_area: int = 14400
    max_variation: float = 0.25
    min_diversity: float = 0.2
    max_evolution: int = 200
    area_threshold: float = 1.01
    min_margin: float = 0.003
    edge_blur_size: int = 5

    def __post_init__(self) -> None:
        super().__post_init__()
        ParameterValidator.require_integers(
            delta=self.delta,
            min_area=self.min_area,
            max_area=self.max_area,
            max_evolution=self.max_evolution,
            edge_blur_size=self.edge_blur_size,
        )
        ParameterValidator.require_finite_numbers(
            max_variation=self.max_variation,
            min_diversity=self.min_diversity,
            area_threshold=self.area_threshold,
            min_margin=self.min_margin,
        )
        if self.delta <= 0:
            raise ValueError(f"delta must be positive, got {self.delta}")
        if self.min_area < 0:
            raise ValueError(f"min_area must not be negative, got {self.min_area}")
        if self.max_area <= self.min_area:
            raise ValueError(
                f"max_area must be greater than min_area, got {self.max_area} and {self.min_area}"
            )
        if self.max_variation <= 0.0:
            raise ValueError(f"max_variation must be positive, got {self.max_variation}")
        if not 0.0 <= self.min_diversity <= 1.0:
            raise ValueError(f"min_diversity must lie in [0, 1], got {self.min_diversity}")
        if self.max_evolution <= 0:
            raise ValueError(f"max_evolution must be positive, got {self.max_evolution}")
        if self.edge_blur_size < 0:
            raise ValueError(f"edge_blur_size must not be negative, got {self.edge_blur_size}")

    def backend_arguments(self) -> BackendArguments:
        """
        Keyword arguments for ``cv2.MSER_create``.

        Returns
        -------
        BackendArguments
            Arguments named as the OpenCV factory declares them.
        """
        return {
            "delta": self.delta,
            "min_area": self.min_area,
            "max_area": self.max_area,
            "max_variation": self.max_variation,
            "min_diversity": self.min_diversity,
            "max_evolution": self.max_evolution,
            "area_threshold": self.area_threshold,
            "min_margin": self.min_margin,
            "edge_blur_size": self.edge_blur_size,
        }
