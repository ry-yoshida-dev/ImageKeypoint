from __future__ import annotations

import subprocess
import sys

import pytest

import image_keypoint


def test_the_package_imports_nothing_of_the_learned_extra() -> None:
    code = (
        "import sys, image_keypoint\n"
        "from image_keypoint import SiftParameters\n"
        "SiftParameters().build_detector()\n"
        "learned = {'torchvision', 'inference_engine', 'model_downloader', 'model_loader'}\n"
        "assert not learned & set(sys.modules)\n"
    )
    _ = subprocess.run([sys.executable, "-c", code], check=True)


def test_an_unknown_name_is_an_attribute_error() -> None:
    with pytest.raises(AttributeError, match="no attribute 'Unknown'"):
        _ = getattr(image_keypoint, "Unknown")  # noqa: B009


@pytest.mark.parametrize(
    "use",
    [
        "image_keypoint.DetectionMethodConfig(image_keypoint.DetectionMethod.ALIKED)",
        "image_keypoint.LomaParameters",
    ],
)
def test_a_missing_extra_is_named_in_the_error(use: str) -> None:
    # A separate process, as the learned modules may already be imported in this one.
    code = f"""
import sys
sys.modules["inference_engine"] = None
import image_keypoint
try:
    {use}
except ImportError as error:
    assert "image-keypoint[learned]" in str(error)
    assert error.__cause__.name == "inference_engine"
else:
    raise AssertionError("no ImportError")
"""
    _ = subprocess.run([sys.executable, "-c", code], check=True)
