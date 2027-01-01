from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("inference_engine", reason="needs the learned extra")

import torch
from inference_engine import Device, Precision, TorchDevicePlacement

from image_keypoint import (
    AlikedModel,
    AlikedParameters,
    DadParameters,
    DedodeModel,
    DescriptorKind,
    DetectionMethod,
    DiskParameters,
    ImageArray,
    LearnedDetectionParameters,
)
from image_keypoint.detection.methods.learned.aliked.network import AlikedNetwork
from image_keypoint.detection.methods.learned.dad.descriptor.network import DedodeNetwork
from image_keypoint.detection.methods.learned.dad.network import DadNetwork
from image_keypoint.detection.methods.learned.disk.network import DiskNetwork
from image_keypoint.detection.methods.learned.network_input import NetworkInput
from image_keypoint.detection.methods.learned.score_map import ScoreMap
from image_keypoint.weights import LomaWeights, WeightsLoader


@pytest.fixture
def untrained(monkeypatch: pytest.MonkeyPatch) -> None:
    """Replace every download by the untrained parameters of the same network."""

    def load(
        loader: WeightsLoader, weights: object, local_path: str | None = None, **options: object
    ) -> dict[str, torch.Tensor]:
        name = str(getattr(weights, "name", ""))
        _ = torch.default_generator.manual_seed(0)
        if name.startswith("aliked"):
            return dict(AlikedNetwork(AlikedModel(name)).state_dict())
        if name.startswith("disk"):
            return dict(DiskNetwork().state_dict())
        if name.startswith("loma"):
            return dict(DedodeNetwork(DedodeModel(name)).state_dict())
        return dict(DadNetwork().state_dict())

    monkeypatch.setattr(WeightsLoader, "load", load)


PARAMETERS: list[LearnedDetectionParameters] = [
    AlikedParameters(
        model=AlikedModel.T16,
        detection_threshold=0.0,
        device=Device.CPU,
        input_long_side=160,
        feature_count=100,
    ),
    DiskParameters(
        detection_threshold=-1e6, device=Device.CPU, input_long_side=160, feature_count=100
    ),
    DadParameters(device=Device.CPU, input_long_side=160, feature_count=100),
    DadParameters(
        descriptor=DedodeModel.LOMA_B64,
        descriptor_input_size=112,
        device=Device.CPU,
        input_long_side=160,
        feature_count=100,
    ),
]


@pytest.mark.usefixtures("untrained")
@pytest.mark.parametrize("parameters", PARAMETERS, ids=lambda p: type(p).__name__)
def test_a_detector_returns_ranked_keypoints_inside_the_image(
    parameters: LearnedDetectionParameters, textured_image: ImageArray
) -> None:
    result = parameters.build_detector().detect(textured_image)
    assert result.method is parameters.method
    assert result.image_shape == textured_image.shape
    assert 0 < len(result) <= 100
    height, width = textured_image.shape
    # A keypoint may be refined to the border of its pixel, or by a pixel of the network input.
    assert np.all(result.coordinates > -3.0)
    assert np.all(result.coordinates < np.array([width + 2, height + 2]))
    assert np.all(np.diff(result.keypoints.responses) <= 0)


@pytest.mark.usefixtures("untrained")
@pytest.mark.parametrize("parameters", PARAMETERS, ids=lambda p: type(p).__name__)
def test_the_mask_does_not_use_up_the_feature_count(
    parameters: LearnedDetectionParameters, textured_image: ImageArray, left_half_mask: np.ndarray
) -> None:
    detector = parameters.build_detector()
    whole = detector.detect(textured_image)
    masked = detector.detect(textured_image, left_half_mask)
    assert np.all(masked.coordinates[:, 0] < 160)
    kept = int(np.count_nonzero(whole.coordinates[:, 0] < 158))
    assert len(masked) >= kept


@pytest.mark.usefixtures("untrained")
def test_a_descriptor_makes_dad_matchable(textured_image: ImageArray) -> None:
    plain, described = (p.build_detector().detect(textured_image) for p in PARAMETERS[2:])
    assert plain.descriptor_kind is DescriptorKind.NONE is DetectionMethod.DAD.descriptor_kind
    assert described.descriptor_kind is DescriptorKind.FLOAT
    assert described.descriptor_dimension == DedodeModel.LOMA_B64.dimension
    assert np.array_equal(plain.coordinates, described.coordinates)


@pytest.mark.usefixtures("untrained")
def test_a_blank_image_is_no_error() -> None:
    blank = np.zeros((40, 60, 3), dtype=np.uint8)
    for parameters in PARAMETERS:
        result = parameters.build_detector().detect(blank)
        assert result.image_shape == (40, 60)


@pytest.mark.usefixtures("untrained")
def test_a_detector_finding_nothing_returns_an_empty_result(textured_image: ImageArray) -> None:
    parameters = DiskParameters(detection_threshold=1e6, device=Device.CPU, input_long_side=160)
    result = parameters.build_detector().detect(textured_image)
    assert result.is_empty
    assert result.image_shape == textured_image.shape


def test_input_positions_map_back_to_the_image() -> None:
    image = np.zeros((40, 80, 3), dtype=np.uint8)
    placement = TorchDevicePlacement(Device.CPU, Precision.FLOAT32)
    network_input = NetworkInput.from_image(image, None, (20, 40), placement)
    corners = torch.tensor([[0.0, 0.0], [39.0, 19.0]])
    # The first pixel of the input covers the first two of the image, centred between them.
    expected = torch.tensor([[0.5, 0.5], [78.5, 38.5]])
    assert torch.allclose(network_input.to_image_coordinates(corners), expected)


def test_the_network_reads_bgr_images_as_rgb() -> None:
    image = np.zeros((32, 32, 3), dtype=np.uint8)
    image[..., 0] = 255
    placement = TorchDevicePlacement(Device.CPU, Precision.FLOAT32)
    pixels = NetworkInput.from_image(image, None, (32, 32), placement).pixels
    assert torch.equal(pixels[0, :, 0, 0], torch.tensor([0.0, 0.0, 1.0]))


def test_peaks_are_ranked_and_refined_towards_the_higher_side() -> None:
    scores = torch.zeros(9, 12)
    scores[2, 3], scores[6, 8], scores[6, 9] = 0.5, 1.0, 0.8
    score_map = ScoreMap(scores)
    indices = score_map.strongest(score_map.local_maxima(1) & (scores > 0), 5)
    assert torch.equal(score_map.coordinates(indices), torch.tensor([[8.0, 6.0], [3.0, 2.0]]))
    offsets = score_map.refined_offsets(indices, 1, 0.1)
    assert 0.0 < float(offsets[0, 0]) < 0.5
    assert offsets[1].abs().max() < 1e-6


@pytest.mark.parametrize(
    ("values", "message"),
    [
        ({"feature_count": 0}, "feature_count"),
        ({"input_long_side": 8}, "input_long_side"),
        ({"weights_path": " "}, "weights_path"),
        ({"detection_threshold": 1.0}, "detection_threshold"),
        ({"suppression_radius": 0}, "suppression_radius"),
    ],
)
def test_invalid_settings_are_rejected(values: dict[str, object], message: str) -> None:
    from dataclass_initializer import DataclassInitializer

    with pytest.raises(ValueError, match=message):
        _ = DataclassInitializer.build(AlikedParameters, values)


def test_the_descriptor_size_must_fit_its_network() -> None:
    with pytest.raises(ValueError, match="multiple of 56"):
        _ = DadParameters(descriptor_input_size=500)


def test_learned_descriptors_have_the_length_their_model_states() -> None:
    assert {model.value: model.descriptor_dimension for model in AlikedModel} == {
        "aliked-t16": 64,
        "aliked-n16": 128,
        "aliked-n16rot": 128,
        "aliked-n32": 128,
    }
    assert [model.dimension for model in DedodeModel] == [64, 128, 256, 256, 256]


@pytest.mark.parametrize("model", list(AlikedModel), ids=lambda model: model.value)
def test_aliked_builds_descriptors_of_that_length(
    model: AlikedModel, monkeypatch: pytest.MonkeyPatch, textured_image: ImageArray
) -> None:
    network = AlikedNetwork(model)
    # The published weights fill the one parameter that starts as zeros.
    _ = network.desc_head.agg_weights.detach().normal_()
    state = dict(network.state_dict())

    def load(loader: WeightsLoader, *values: object, **options: object) -> dict[str, torch.Tensor]:
        return state

    monkeypatch.setattr(WeightsLoader, "load", load)
    parameters = AlikedParameters(
        model=model, detection_threshold=0.0, device=Device.CPU, input_long_side=96
    )
    result = parameters.build_detector().detect(textured_image)
    assert result.descriptors is not None
    assert result.descriptor_dimension == model.descriptor_dimension
    assert np.allclose(np.linalg.norm(result.descriptors, axis=1), 1.0, atol=1e-4)


def test_every_descriptor_names_a_published_file() -> None:
    for model in DedodeModel:
        assert LomaWeights.CATALOG.get(model.weights_name).name == model.weights_name


def test_the_large_descriptor_fits_any_multiple_of_its_patch() -> None:
    # The meta device computes shapes only: the network itself has 300 million parameters.
    with torch.device("meta"):
        network = DedodeNetwork(DedodeModel.LOMA_G256)
        dense = network(torch.zeros(1, 3, 112, 168))
    assert dense.shape == (1, 256, 112, 168)


def test_weights_are_read_from_a_local_file(tmp_path: Path) -> None:
    path = tmp_path / "weights.pt"
    first, second = torch.ones(2), torch.zeros(3)
    torch.save({"model": {"a.bias": first, "b.bias": second}}, path)
    weights = LomaWeights.CATALOG.get("loma_b64")
    loader = WeightsLoader()
    found = loader.load(weights, str(path), state_key="model", prefix="b.")
    assert list(found) == ["bias"]
    assert torch.equal(found["bias"], second)
    assert set(loader.load(weights, str(path), state_key="model")) == {"a.bias", "b.bias"}
    with pytest.raises(ValueError, match="no parameters starting with 'c.'"):
        _ = loader.load(weights, str(path), state_key="model", prefix="c.")
