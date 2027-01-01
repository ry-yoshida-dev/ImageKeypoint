from __future__ import annotations

import dataclasses
from importlib.resources import files
from importlib.resources.abc import Traversable
from importlib.util import find_spec
from typing import cast

import pytest
from dataclass_initializer import DataclassInitializer
from dictconfig_handler import DictConfigHandler
from omegaconf import DictConfig, OmegaConf

from image_keypoint import (
    DenseFlowDrawer,
    DescriptorKind,
    DetectionMethod,
    DetectionMethodConfig,
    FarnebackParameters,
    GeometricModel,
    GeometricModelFitter,
    KeypointDrawer,
    MatchDrawer,
    MatchingParameters,
    SearchMethod,
    SearchMethodConfig,
    SiftParameters,
    SparseFlowAlgorithm,
    SparseFlowDrawer,
    SparseFlowParameters,
)

CONFIG: Traversable = files("image_keypoint") / "config"
DETECTION_FAMILIES: dict[DetectionMethod, str] = {
    DetectionMethod.SIFT: "scale_invariant",
    DetectionMethod.KAZE: "scale_invariant",
    DetectionMethod.AKAZE: "scale_invariant",
    DetectionMethod.ORB: "scale_invariant",
    DetectionMethod.BRISK: "scale_invariant",
    DetectionMethod.FAST: "segment_test",
    DetectionMethod.AGAST: "segment_test",
    DetectionMethod.MSER: "region",
    DetectionMethod.SIMPLE_BLOB: "region",
    DetectionMethod.HARRIS: "corner_response",
    DetectionMethod.SHI_TOMASI: "corner_response",
    DetectionMethod.ALIKED: "learned",
    DetectionMethod.DISK: "learned",
    DetectionMethod.DAD: "learned",
}
INSTALLED_METHODS = [
    method
    for method in DetectionMethod
    if not method.is_learned or find_spec("inference_engine") is not None
]


def build[T](cls: type[T], *path: str) -> T:
    preset = CONFIG.joinpath(*path)
    cfg = OmegaConf.create({"preset": OmegaConf.create(preset.read_text())})
    assert isinstance(cfg, DictConfig)
    return DictConfigHandler(cfg).build_dataclass(cls, "preset")


def written_keys(*path: str) -> dict[str, object]:
    section = OmegaConf.to_container(OmegaConf.create(CONFIG.joinpath(*path).read_text()))
    assert isinstance(section, dict)
    return cast(dict[str, object], section)


def field_names(instance: object) -> set[str]:
    assert dataclasses.is_dataclass(instance)
    return {field.name for field in dataclasses.fields(instance) if field.init}


@pytest.mark.parametrize("method", INSTALLED_METHODS, ids=lambda method: method.value)
def test_every_detection_method_has_a_preset_of_its_defaults(method: DetectionMethod) -> None:
    path = ("detection", DETECTION_FAMILIES[method], f"{method.name.lower()}.yaml")
    config = build(DetectionMethodConfig, *path)
    assert config.method is method
    assert config == DetectionMethodConfig(method)
    parameters = cast(dict[str, object], written_keys(*path)["parameters"])
    assert set(parameters) == field_names(config.build_parameters())


def test_detection_presets_mirror_the_method_families() -> None:
    written = {
        (family.name, preset.name)
        for family in CONFIG.joinpath("detection").iterdir()
        for preset in family.iterdir()
    }
    expected = {
        (family, f"{method.name.lower()}.yaml") for method, family in DETECTION_FAMILIES.items()
    }
    # DaD has one more preset per descriptor, which test_learned_presets.py covers.
    written = {preset for preset in written if not preset[1].startswith("dad_")}
    assert written == expected


@pytest.mark.parametrize("method", list(SearchMethod), ids=lambda method: method.value)
def test_every_search_method_has_a_preset_of_its_defaults(method: SearchMethod) -> None:
    path = ("matching", "search", f"{method.value}.yaml")
    config = build(SearchMethodConfig, *path)
    assert config == SearchMethodConfig(method)
    parameters = cast(dict[str, object], written_keys(*path)["parameters"])
    assert set(parameters) == field_names(config.build_parameters())


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        (
            "float_descriptors.yaml",
            MatchingParameters(descriptor_kind=DescriptorKind.FLOAT),
        ),
        (
            "binary_descriptors.yaml",
            MatchingParameters(descriptor_kind=DescriptorKind.BINARY),
        ),
        ("geometry/fundamental.yaml", GeometricModelFitter(model=GeometricModel.FUNDAMENTAL)),
        ("geometry/homography.yaml", GeometricModelFitter(model=GeometricModel.HOMOGRAPHY)),
    ],
)
def test_matching_presets_equal_the_defaults(name: str, expected: object) -> None:
    path = ("matching", *name.split("/"))
    assert build(type(expected), *path) == expected
    assert set(written_keys(*path)) == field_names(expected)


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("dense/farneback.yaml", FarnebackParameters()),
        (
            "sparse/pyramidal_lucas_kanade.yaml",
            SparseFlowParameters(algorithm=SparseFlowAlgorithm.PYRAMIDAL_LUCAS_KANADE),
        ),
        ("sparse/rlof.yaml", SparseFlowParameters(algorithm=SparseFlowAlgorithm.RLOF)),
    ],
)
def test_flow_presets_equal_the_defaults(name: str, expected: object) -> None:
    path = ("flow", *name.split("/"))
    assert build(type(expected), *path) == expected
    assert set(written_keys(*path)) == field_names(expected)


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("keypoint_drawer.yaml", KeypointDrawer()),
        ("match_drawer.yaml", MatchDrawer()),
        ("dense_flow_drawer.yaml", DenseFlowDrawer()),
        ("sparse_flow_drawer.yaml", SparseFlowDrawer()),
    ],
)
def test_visualization_presets_equal_the_defaults(name: str, expected: object) -> None:
    path = ("visualization", name)
    assert build(type(expected), *path) == expected
    assert set(written_keys(*path)) == field_names(expected)


def test_missing_parameters_take_the_defaults() -> None:
    config = DataclassInitializer.build(DetectionMethodConfig, {"method": "SIFT"})
    assert config.build_parameters() == SiftParameters()


def test_a_nested_method_builds_inside_matching_parameters() -> None:
    parameters = DataclassInitializer.build(
        MatchingParameters,
        {
            "descriptor_kind": "binary",
            "search": {"method": "flann", "parameters": {"checks": 100}},
        },
    )
    assert parameters.search == SearchMethodConfig(SearchMethod.FLANN, {"checks": 100})


def test_invalid_parameters_are_rejected_on_construction() -> None:
    with pytest.raises(ValueError, match="sigma must be positive"):
        DetectionMethodConfig(DetectionMethod.SIFT, {"sigma": -1.0})
    with pytest.raises(ValueError):
        SearchMethodConfig(SearchMethod.NUMPY, {"unknown": 1})
