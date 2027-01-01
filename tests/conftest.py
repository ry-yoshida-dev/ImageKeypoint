from __future__ import annotations

import cv2
import numpy as np
import pytest

from image_keypoint import ImageArray


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--run-pretrained",
        action="store_true",
        help="run the tests that download real model weights",
    )


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if config.getoption("--run-pretrained"):
        return
    skip = pytest.mark.skip(reason="needs --run-pretrained")
    for item in items:
        if "pretrained" in item.keywords:
            item.add_marker(skip)


IMAGE_HEIGHT = 240
IMAGE_WIDTH = 320


@pytest.fixture(scope="session")
def textured_image() -> ImageArray:
    """
    Blurred noise, which every detector in the package finds keypoints in.

    Returns
    -------
    ImageArray
        Grayscale image with shape ``(240, 320)``.
    """
    noise = np.random.default_rng(1234).random((IMAGE_HEIGHT, IMAGE_WIDTH)) * 255
    return np.ascontiguousarray(cv2.GaussianBlur(noise.astype(np.uint8), (5, 5), 0), dtype=np.uint8)


@pytest.fixture(scope="session")
def true_homography() -> np.ndarray:
    """
    Known homography used to generate the second view.

    Returns
    -------
    np.ndarray
        Matrix with shape ``(3, 3)`` combining a rotation, a scale and a translation.
    """
    rotation = cv2.getRotationMatrix2D((IMAGE_WIDTH / 2, IMAGE_HEIGHT / 2), 8.0, 1.05)
    matrix = np.vstack([rotation, [0.0, 0.0, 1.0]])
    matrix[0, 2] += 11.0
    matrix[1, 2] += 6.0
    return matrix


@pytest.fixture(scope="session")
def warped_image(
    textured_image: ImageArray,
    true_homography: np.ndarray,
) -> ImageArray:
    """
    Return the textured image seen through ``true_homography``.

    Returns
    -------
    ImageArray
        Grayscale image with shape ``(240, 320)``.
    """
    return np.ascontiguousarray(
        cv2.warpPerspective(
            textured_image,
            true_homography,
            (IMAGE_WIDTH, IMAGE_HEIGHT),
        ),
        dtype=np.uint8,
    )


@pytest.fixture(scope="session")
def shifted_image(textured_image: ImageArray) -> ImageArray:
    """
    Return the textured image translated by a known integer offset.

    Returns
    -------
    ImageArray
        Grayscale image with shape ``(240, 320)``.
    """
    translation = np.array([[1.0, 0.0, 6.0], [0.0, 1.0, -4.0]], dtype=np.float32)
    return np.ascontiguousarray(
        cv2.warpAffine(
            textured_image,
            translation,
            (IMAGE_WIDTH, IMAGE_HEIGHT),
            borderMode=cv2.BORDER_REFLECT,
        ),
        dtype=np.uint8,
    )


@pytest.fixture
def left_half_mask() -> np.ndarray:
    """
    Mask allowing the left half of the fixture images.

    Returns
    -------
    np.ndarray
        Mask with shape ``(240, 320)`` and ``uint8`` values.
    """
    mask = np.zeros((IMAGE_HEIGHT, IMAGE_WIDTH), dtype=np.uint8)
    mask[:, : IMAGE_WIDTH // 2] = 1
    return mask
