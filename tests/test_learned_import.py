from __future__ import annotations

import subprocess
import sys

import pytest

import image_keypoint
from image_keypoint import DetectionMethod, DetectionMethodConfig, LearnedExtra


def test_the_package_imports_nothing_of_the_learned_extra() -> None:
    code = (
        "import sys, image_keypoint\n"
        "from image_keypoint import LearnedExtra, SiftParameters\n"
        "SiftParameters().build_detector()\n"
        "assert not set(LearnedExtra.MODULES) & set(sys.modules)\n"
    )
    _ = subprocess.run([sys.executable, "-c", code], check=True)


def test_an_unknown_name_is_an_attribute_error() -> None:
    with pytest.raises(AttributeError, match="no attribute 'Unknown'"):
        _ = getattr(image_keypoint, "Unknown")  # noqa: B009


def test_a_missing_extra_is_named_in_the_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(LearnedExtra, "MODULES", ("a_package_that_does_not_exist",))
    with pytest.raises(ImportError, match=r"image-keypoint\[learned\]"):
        _ = DetectionMethodConfig(DetectionMethod.ALIKED)
    with pytest.raises(ImportError, match="a_package_that_does_not_exist"):
        _ = image_keypoint.__getattr__("LomaParameters")
