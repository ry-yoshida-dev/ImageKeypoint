from __future__ import annotations

import numpy as np
import pytest

from image_keypoint import (
    DescriptorKind,
    DetectionMethod,
    DetectionParameters,
    DetectionResult,
    HarrisParameters,
    ImageArray,
    ShiTomasiParameters,
)

FEATURE2D_METHODS = [method for method in DetectionMethod if method.is_feature2d_backed]


@pytest.mark.parametrize("method", FEATURE2D_METHODS, ids=lambda m: m.value)
def test_every_feature2d_method_runs(
    method: DetectionMethod,
    textured_image: ImageArray,
) -> None:
    result = DetectionParameters(method=method).build_detector().detect(textured_image)
    assert isinstance(result, DetectionResult)
    assert result.method is method
    assert len(result) == result.keypoints.count


@pytest.mark.parametrize("method", FEATURE2D_METHODS, ids=lambda m: m.value)
def test_descriptor_kind_matches_the_method(
    method: DetectionMethod,
    textured_image: ImageArray,
) -> None:
    result = DetectionParameters(method=method).build_detector().detect(textured_image)
    if result.is_empty:
        pytest.skip(f"{method.value} found no keypoints in the fixture image")
    assert result.descriptor_kind is method.descriptor_kind


@pytest.mark.parametrize("method", FEATURE2D_METHODS, ids=lambda m: m.value)
def test_descriptors_align_with_keypoints(
    method: DetectionMethod,
    textured_image: ImageArray,
) -> None:
    result = DetectionParameters(method=method).build_detector().detect(textured_image)
    if result.descriptors is None:
        pytest.skip(f"{method.value} produces no descriptors")
    assert result.descriptors.shape[0] == len(result)


def test_mask_restricts_keypoints_to_the_allowed_region(
    textured_image: ImageArray,
    left_half_mask: np.ndarray,
) -> None:
    detector = DetectionParameters(method=DetectionMethod.SIFT).build_detector()
    masked = detector.detect(textured_image, left_half_mask)
    assert len(masked) > 0
    assert bool(np.all(masked.keypoints.x < textured_image.shape[1] / 2))


def test_mask_is_honoured_by_methods_that_ignore_it(
    textured_image: ImageArray,
    left_half_mask: np.ndarray,
) -> None:
    detector = DetectionParameters(method=DetectionMethod.SIMPLE_BLOB).build_detector()
    masked = detector.detect(textured_image, left_half_mask)
    assert bool(np.all(masked.keypoints.x < textured_image.shape[1] / 2))


def test_mask_shape_must_match_the_image(textured_image: ImageArray) -> None:
    detector = DetectionParameters(method=DetectionMethod.SIFT).build_detector()
    with pytest.raises(ValueError, match="mask shape must match the image"):
        detector.detect(textured_image, np.ones((7, 7), dtype=np.uint8))


def test_scaling_maps_coordinates_back_to_the_input_image(
    textured_image: ImageArray,
) -> None:
    height, width = textured_image.shape[:2]
    detector = DetectionParameters(
        method=DetectionMethod.SIFT,
        scale_factor=0.5,
    ).build_detector()
    result = detector.detect(textured_image)
    assert len(result) > 0
    assert bool(np.all(result.keypoints.inside_bounds(height, width)))


def test_max_keypoints_caps_the_result(textured_image: ImageArray) -> None:
    detector = DetectionParameters(
        method=DetectionMethod.SIFT,
        max_keypoints=25,
    ).build_detector()
    assert len(detector.detect(textured_image)) == 25


def test_brief_adds_binary_descriptors(textured_image: ImageArray) -> None:
    detector = DetectionParameters(
        method=DetectionMethod.FAST,
        is_brief_applied=True,
    ).build_detector()
    result = detector.detect(textured_image)
    assert result.descriptor_kind is DescriptorKind.BINARY
    assert result.descriptors is not None


def test_brief_is_rejected_for_methods_that_cannot_take_it() -> None:
    with pytest.raises(ValueError, match="BRIEF descriptors are not available"):
        DetectionParameters(method=DetectionMethod.SIFT, is_brief_applied=True)


def test_harris_reports_a_response_per_corner(textured_image: ImageArray) -> None:
    result = HarrisParameters(response_threshold=0.05).build_detector().detect(textured_image)
    assert len(result) > 0
    assert result.keypoints.is_response_available


def test_harris_suppression_reduces_the_corner_count(
    textured_image: ImageArray,
) -> None:
    suppressed = HarrisParameters(response_threshold=0.05).build_detector().detect(textured_image)
    raw = (
        HarrisParameters(
            response_threshold=0.05,
            is_non_max_suppressed=False,
        )
        .build_detector()
        .detect(textured_image)
    )
    assert len(suppressed) < len(raw)


def test_shi_tomasi_honours_its_corner_cap(textured_image: ImageArray) -> None:
    result = ShiTomasiParameters(max_corners=40).build_detector().detect(textured_image)
    assert len(result) <= 40


def test_base_parameters_reject_the_corner_methods() -> None:
    parameters = DetectionParameters(method=DetectionMethod.HARRIS)
    with pytest.raises(ValueError, match="needs HarrisParameters"):
        parameters.build_detector()


def test_harris_parameters_reject_a_foreign_method() -> None:
    with pytest.raises(ValueError, match="HarrisParameters configures"):
        HarrisParameters(method=DetectionMethod.SIFT)


def test_negative_scale_factor_is_rejected() -> None:
    with pytest.raises(ValueError, match="scale_factor must be positive"):
        DetectionParameters(scale_factor=0.0)


def test_result_filtering_keeps_descriptors_aligned(
    textured_image: ImageArray,
) -> None:
    result = (
        DetectionParameters(method=DetectionMethod.SIFT).build_detector().detect(textured_image)
    )
    kept = result.top_by_response(10)
    assert kept.descriptors is not None
    assert kept.descriptors.shape[0] == len(kept) == 10


def test_empty_result_is_consistent() -> None:
    result = DetectionResult.empty(DetectionMethod.SIFT)
    assert result.is_empty
    assert result.descriptor_kind is DescriptorKind.NONE
    assert result.descriptor_dimension == 0
