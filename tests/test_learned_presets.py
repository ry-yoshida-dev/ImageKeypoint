from __future__ import annotations

import dataclasses

import pytest

from image_keypoint import LearnedExtra

if not LearnedExtra.is_installed():
    pytest.skip("needs the learned extra", allow_module_level=True)

from importlib.resources import files
from importlib.resources.abc import Traversable

from dictconfig_handler import DictConfigHandler
from omegaconf import DictConfig, OmegaConf

from image_keypoint import (
    DadParameters,
    DedodeModel,
    DetectionMethodConfig,
    LearnedMatchingMethodConfig,
    LearnedMatchingParameters,
    LightGlueModel,
    LightGlueParameters,
    LomaModel,
    LomaParameters,
)

CONFIG: Traversable = files("image_keypoint") / "config"
MATCHERS: dict[str, LearnedMatchingParameters] = {
    **{f"light_glue_{m.name.lower()}": LightGlueParameters(model=m) for m in LightGlueModel},
    **{model.value: LomaParameters(model=model) for model in LomaModel},
}


def section(*path: str) -> DictConfig:
    preset = CONFIG.joinpath(*path)
    cfg = OmegaConf.create({"preset": OmegaConf.create(preset.read_text())})
    assert isinstance(cfg, DictConfig)
    return cfg


def test_every_matcher_has_a_preset_and_no_other_exists() -> None:
    written = {preset.name for preset in CONFIG.joinpath("matching", "learned").iterdir()}
    assert written == {f"{name}.yaml" for name in MATCHERS}


@pytest.mark.parametrize("name", list(MATCHERS))
def test_matcher_presets_hold_every_field_at_its_default(name: str) -> None:
    cfg = section("matching", "learned", f"{name}.yaml")
    built = DictConfigHandler(cfg).build_dataclass(LearnedMatchingMethodConfig, "preset")
    assert built.build_parameters() == MATCHERS[name]
    fields = {field.name for field in dataclasses.fields(MATCHERS[name])}
    assert set(cfg.preset.parameters) == fields


@pytest.mark.parametrize("descriptor", list(DedodeModel), ids=lambda model: model.value)
def test_dad_has_a_preset_per_descriptor(descriptor: DedodeModel) -> None:
    cfg = section("detection", "learned", f"dad_{descriptor.value}.yaml")
    built = DictConfigHandler(cfg).build_dataclass(DetectionMethodConfig, "preset")
    assert built.build_parameters() == DadParameters(descriptor=descriptor)


@pytest.mark.parametrize("model", list(LomaModel), ids=lambda model: model.value)
def test_a_loma_preset_has_a_detection_preset_to_go_with_it(model: LomaModel) -> None:
    name = f"dad_{model.descriptor_model.value}.yaml"
    assert CONFIG.joinpath("detection", "learned", name).is_file()
