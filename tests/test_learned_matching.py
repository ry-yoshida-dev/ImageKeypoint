from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("inference_engine", reason="needs the learned extra")

import torch
from inference_engine import Device

from image_keypoint import (
    AlikedParameters,
    DadParameters,
    DetectionMatcher,
    DetectionMethod,
    DetectionResult,
    DiskParameters,
    GeometricModel,
    ImageArray,
    KeypointArray,
    LearnedDetectionParameters,
    LearnedMatchingMethod,
    LearnedMatchingMethodConfig,
    LearnedMatchingParameters,
    LightGlueModel,
    LightGlueParameters,
    LomaModel,
    LomaParameters,
    SiftDescriptorNormalization,
    SiftParameters,
)
from image_keypoint.matching.learned.methods.light_glue.network import LightGlueNetwork
from image_keypoint.matching.learned.methods.loma.matcher import LomaMatcher
from image_keypoint.matching.learned.methods.loma.network import LomaNetwork
from image_keypoint.matching.learned.network import MutualMatches
from image_keypoint.weights import WeightsLoader


@pytest.fixture
def untrained(monkeypatch: pytest.MonkeyPatch) -> None:
    """Replace every download by untrained parameters under the published names."""

    def load(loader: WeightsLoader, weights: object, *options: object) -> dict[str, torch.Tensor]:
        name = str(getattr(weights, "name", ""))
        _ = torch.default_generator.manual_seed(0)
        if name.endswith("lightglue"):
            network = LightGlueNetwork(
                128,
                4 if name.startswith("sift") else 2,
                stopping_confidence=None,
                pruning_confidence=None,
            )
            return {
                **network.state_dict(),
                "confidence_thresholds": torch.zeros(9),
                "log_assignment.0.r": torch.zeros(1),
            }
        state = {
            key.replace("assignment.", "log_assignment.8."): value
            for key, value in LomaNetwork(LomaModel(name)).state_dict().items()
        }
        unused = ("log_assignment.0.final_proj.bias", "_detector.x", "_descriptor.x")
        return {**state, **{key: torch.zeros(1) for key in unused}}

    monkeypatch.setattr(WeightsLoader, "load", load)


def detections(
    method: DetectionMethod, count: int, dimension: int, seed: int = 0
) -> DetectionResult:
    generator = np.random.default_rng(seed)
    descriptors = generator.normal(size=(count, dimension)).astype(np.float32)
    descriptors /= np.maximum(np.linalg.norm(descriptors, axis=1, keepdims=True), 1e-6)
    return DetectionResult(
        method=method,
        keypoints=KeypointArray.from_coordinates(
            generator.uniform(0, 99, size=(count, 2)),
            sizes=np.full(count, 4.0),
            angles=np.full(count, 30.0),
        ),
        descriptors=descriptors,
        image_shape=(100, 100),
    )


MATCHERS: list[LearnedMatchingParameters] = [
    *(
        LightGlueParameters(model=model, device=Device.CPU, confidence_threshold=0.0)
        for model in LightGlueModel
    ),
    LomaParameters(model=LomaModel.LOMA_B64, device=Device.CPU, confidence_threshold=0.0),
    LomaParameters(model=LomaModel.LOMA_B, device=Device.CPU, confidence_threshold=0.0),
]


@pytest.mark.usefixtures("untrained")
@pytest.mark.parametrize("parameters", MATCHERS, ids=lambda p: p.model.value)
def test_a_matcher_returns_one_to_one_matches_by_confidence(
    parameters: LearnedMatchingParameters,
) -> None:
    query = detections(parameters.detection_method, 40, parameters.descriptor_dimension)
    gallery = detections(parameters.detection_method, 30, parameters.descriptor_dimension, seed=1)
    matcher: DetectionMatcher = parameters.build_matcher()
    matched = matcher.match(query, gallery)
    assert matched.query is query
    assert 0 < len(matched) <= 30
    assert len(set(matched.matches.query_indices.tolist())) == len(matched)
    assert len(set(matched.matches.gallery_indices.tolist())) == len(matched)
    assert np.all(np.diff(matched.matches.distances) >= 0)
    assert np.all((matched.matches.distances >= 0) & (matched.matches.distances < 1))


@pytest.mark.usefixtures("untrained")
@pytest.mark.parametrize("parameters", MATCHERS, ids=lambda p: p.model.value)
def test_a_side_that_detected_nothing_gives_no_matches(
    parameters: LearnedMatchingParameters,
) -> None:
    query = detections(parameters.detection_method, 5, parameters.descriptor_dimension)
    matched = parameters.build_matcher().match(
        query, DetectionResult.empty(parameters.detection_method)
    )
    assert matched.matches.is_empty


@pytest.mark.usefixtures("untrained")
def test_detections_the_weights_do_not_know_are_rejected() -> None:
    matcher = LightGlueParameters(model=LightGlueModel.ALIKED, device=Device.CPU).build_matcher()
    good = detections(DetectionMethod.ALIKED, 5, 128)
    with pytest.raises(ValueError, match="trained on ALIKED"):
        _ = matcher.match(good, detections(DetectionMethod.DISK, 5, 128))
    with pytest.raises(ValueError, match="64 dimensions"):
        _ = matcher.match(detections(DetectionMethod.ALIKED, 5, 64), good)
    without_shape = DetectionResult(good.method, good.keypoints, good.descriptors)
    with pytest.raises(ValueError, match="image_shape"):
        _ = matcher.match(good, without_shape)
    with pytest.raises(ValueError, match="no real-valued descriptors"):
        _ = matcher.match(DetectionResult(good.method, good.keypoints, None, (9, 9)), good)


@pytest.mark.usefixtures("untrained")
def test_sift_must_be_root_sift(textured_image: ImageArray) -> None:
    matcher = LightGlueParameters(model=LightGlueModel.SIFT, device=Device.CPU).build_matcher()
    plain = SiftParameters(feature_count=50).build_detector().detect(textured_image)
    with pytest.raises(ValueError, match="RootSIFT"):
        _ = matcher.match(plain, plain)


@pytest.mark.usefixtures("untrained")
@pytest.mark.parametrize("stopping", [None, 0.5])
def test_dropping_keypoints_keeps_the_original_rows(stopping: float | None) -> None:
    parameters = LightGlueParameters(
        device=Device.CPU,
        confidence_threshold=0.0,
        stopping_confidence=stopping,
        pruning_confidence=0.5,
    )
    query, gallery = (detections(DetectionMethod.ALIKED, 60, 128, seed) for seed in (0, 1))
    matched = parameters.build_matcher().match(query, gallery)
    if not matched.matches.is_empty:
        assert matched.matches.query_indices.max() < 60


def test_mutual_matches_need_agreement_and_confidence() -> None:
    probabilities = torch.tensor([[0.9, 0.0, 0.0], [0.8, 0.0, 0.0], [0.0, 0.0, 0.05]])
    found = MutualMatches.from_probabilities(probabilities, 0.1)
    assert torch.equal(found.query_indices, torch.tensor([0]))
    assert torch.equal(found.gallery_indices, torch.tensor([0]))


@pytest.mark.pretrained
@pytest.mark.parametrize(
    ("detection", "matching"),
    [
        (AlikedParameters(), LightGlueParameters(model=LightGlueModel.ALIKED)),
        (DiskParameters(), LightGlueParameters(model=LightGlueModel.DISK)),
        (
            SiftParameters(descriptor_normalization=SiftDescriptorNormalization.ROOT),
            LightGlueParameters(model=LightGlueModel.SIFT),
        ),
        *(
            (DadParameters(descriptor=model.descriptor_model), LomaParameters(model=model))
            for model in (LomaModel.LOMA_B64, LomaModel.LOMA_B128)
        ),
    ],
    ids=["aliked", "disk", "sift", "loma_b64", "loma_b128"],
)
def test_the_true_homography_is_recovered(
    detection: LearnedDetectionParameters | SiftParameters,
    matching: LearnedMatchingParameters,
    textured_image: ImageArray,
    warped_image: ImageArray,
    true_homography: np.ndarray,
) -> None:
    detector = detection.build_detector()
    matched = matching.build_matcher().match(
        detector.detect(textured_image), detector.detect(warped_image)
    )
    assert len(matched) >= 50
    estimation = matched.estimate_geometry(model=GeometricModel.HOMOGRAPHY)
    assert estimation.is_inlier.mean() > 0.8
    corners = np.array([[0, 0, 1], [319, 0, 1], [0, 239, 1], [319, 239, 1]], dtype=np.float64).T
    expected, actual = true_homography @ corners, estimation.matrix @ corners
    assert np.abs(expected[:2] / expected[2] - actual[:2] / actual[2]).max() < 1.0


@pytest.mark.usefixtures("untrained")
def test_loma_reads_positions_relative_to_the_image() -> None:
    matcher = LomaParameters(model=LomaModel.LOMA_B64, device=Device.CPU).build_matcher()
    assert isinstance(matcher, LomaMatcher)
    seen: list[torch.Tensor] = []

    def record(module: torch.nn.Module, inputs: tuple[torch.Tensor, ...]) -> None:
        seen.extend(inputs[2:4])

    _ = matcher.network.register_forward_pre_hook(record)
    # Pixel centres lie at halves, so an image of 100 x 200 spans -0.5 to 99.5 and 199.5.
    keypoints = KeypointArray.from_coordinates(
        np.array([[-0.5, -0.5], [199.5, 99.5], [99.5, 24.5]])
    )
    side = DetectionResult(
        DetectionMethod.DAD, keypoints, np.ones((3, 64), dtype=np.float32), (100, 200)
    )
    _ = matcher.match(side, side)
    expected = torch.tensor([[[-1.0, -1.0], [1.0, 1.0], [0.0, -0.5]]])
    assert torch.equal(seen[0], expected)
    assert torch.equal(seen[1], expected)


class RunCounter:
    """Counts the layers that were run."""

    def __init__(self, *layers: torch.nn.Module) -> None:
        self.count = 0
        for layer in layers:
            _ = layer.register_forward_hook(self._record)

    def _record(self, module: torch.nn.Module, inputs: object, output: object) -> None:
        self.count += 1


def light_glue(
    matchability: float, settled: float, *, stopping: float | None, pruning: float | None
) -> LightGlueNetwork:
    """
    Build an untrained network that gives every keypoint the same confidences.

    Parameters
    ----------
    matchability : float
        Logit of having a match.
    settled : float
        Logit of being settled.
    stopping : float | None
        Share of settled keypoints at which to stop.
    pruning : float | None
        Confidence of having no match at which to drop a keypoint.

    Returns
    -------
    LightGlueNetwork
        Network for descriptors of 16 dimensions.
    """
    _ = torch.default_generator.manual_seed(0)
    network = LightGlueNetwork(16, 2, stopping_confidence=stopping, pruning_confidence=pruning)
    for name, parameter in network.named_parameters():
        if "matchability" in name or "token_confidence" in name:
            value = matchability if "matchability" in name else settled
            _ = parameter.detach().fill_(value if name.endswith("bias") else 0.0)
    return network.eval()


@pytest.mark.parametrize(
    ("matchability", "settled", "stopping", "is_matched"),
    [
        (10.0, 10.0, None, True),
        (-10.0, 10.0, None, False),
        # A keypoint that is not settled yet stays, whatever its matchability.
        (-10.0, -10.0, 0.99, True),
    ],
    ids=["matchable", "unmatchable", "unsettled"],
)
def test_light_glue_drops_only_settled_keypoints_without_a_match(
    matchability: float, settled: float, stopping: float | None, is_matched: bool
) -> None:
    network = light_glue(matchability, settled, stopping=stopping, pruning=0.95)
    last_layer = RunCounter(network.transformers[-1])
    generator = torch.Generator().manual_seed(1)
    descriptors, positions = (torch.randn(1, 12, size, generator=generator) for size in (16, 2))
    with torch.inference_mode():
        found = network(descriptors, descriptors, positions, positions, -1.0)
    # The last layer is only reached while both images still have keypoints.
    assert last_layer.count == int(is_matched)
    assert (len(found.query_indices) > 0) is is_matched


@pytest.mark.parametrize(("settled", "layer_count"), [(10.0, 1), (-10.0, 9)])
def test_light_glue_stops_once_the_keypoints_are_settled(settled: float, layer_count: int) -> None:
    network = light_glue(10.0, settled, stopping=0.95, pruning=None)
    layers = RunCounter(*network.transformers)
    descriptors, positions = torch.ones(1, 4, 16), torch.zeros(1, 4, 2)
    with torch.inference_mode():
        _ = network(descriptors, descriptors, positions, positions, 0.0)
    assert layers.count == layer_count


@pytest.mark.usefixtures("untrained")
def test_sift_without_orientations_is_rejected() -> None:
    matcher = LightGlueParameters(model=LightGlueModel.SIFT, device=Device.CPU).build_matcher()
    good = detections(DetectionMethod.SIFT, 5, 128)
    bare = DetectionResult(
        good.method,
        KeypointArray.from_coordinates(good.coordinates),
        good.descriptors,
        good.image_shape,
    )
    with pytest.raises(ValueError, match="size and an orientation"):
        _ = matcher.match(good, bare)


def test_matcher_settings_state_the_length_of_their_descriptors() -> None:
    assert [parameters.descriptor_dimension for parameters in MATCHERS] == [
        *(128 for _ in LightGlueModel),
        64,
        256,
    ]


def test_larger_loma_matchers_have_more_channels() -> None:
    channels = {model: model.dimension for model in LomaModel}
    assert channels[LomaModel.LOMA_B] == channels[LomaModel.LOMA_R] == 256
    assert channels[LomaModel.LOMA_L] == channels[LomaModel.COMMERCIAL_LOMA_L] == 512
    assert channels[LomaModel.LOMA_G] == channels[LomaModel.COMMERCIAL_LOMA_G] == 1024


def test_equal_matching_configurations_compare_equal() -> None:
    default = LearnedMatchingMethodConfig(LearnedMatchingMethod.LIGHT_GLUE)
    explicit = LearnedMatchingMethodConfig(
        LearnedMatchingMethod.LIGHT_GLUE,
        {"confidence_threshold": LightGlueParameters().confidence_threshold},
    )
    assert default == explicit
    assert hash(default) == hash(explicit)
    assert default != LearnedMatchingMethodConfig(LearnedMatchingMethod.LOMA)
