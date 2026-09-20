from __future__ import annotations

import numpy as np
import pytest

from image_keypoint import (
    DenseFlowDrawer,
    DenseFlowResult,
    DescriptorKind,
    DetectionMethod,
    DetectionParameters,
    ImageArray,
    KeypointArray,
    KeypointDrawer,
    KeypointMatcher,
    MatchDrawer,
    MatchingParameters,
    SideBySideLayout,
    SparseFlowDrawer,
    SparseFlowResult,
)

CHANNEL_COUNT = 3


def test_keypoint_drawer_returns_a_colour_copy(textured_image: ImageArray) -> None:
    keypoints = (
        DetectionParameters(
            method=DetectionMethod.SIFT,
            max_keypoints=30,
        )
        .build_detector()
        .detect(textured_image)
        .keypoints
    )
    canvas = KeypointDrawer().draw(textured_image, keypoints)
    assert canvas.shape == (*textured_image.shape[:2], CHANNEL_COUNT)
    assert canvas.dtype == np.uint8
    assert textured_image.ndim == 2


def test_keypoint_drawer_marks_the_image(textured_image: ImageArray) -> None:
    keypoints = KeypointArray.from_coordinates(np.array([[100.0, 80.0]]), sizes=np.array([20.0]))
    canvas = KeypointDrawer(color=(0, 0, 255)).draw(textured_image, keypoints)
    assert bool(np.any(canvas[:, :, 2] == 255))


def test_keypoint_drawer_handles_an_empty_array(textured_image: ImageArray) -> None:
    canvas = KeypointDrawer().draw(textured_image, KeypointArray.empty())
    assert canvas.shape == (*textured_image.shape[:2], CHANNEL_COUNT)


@pytest.mark.parametrize("layout", list(SideBySideLayout), ids=lambda l: l.value)
def test_match_drawer_composes_both_images(
    layout: SideBySideLayout,
    textured_image: ImageArray,
    warped_image: ImageArray,
) -> None:
    detector = DetectionParameters(
        method=DetectionMethod.SIFT,
        max_keypoints=200,
    ).build_detector()
    matcher = KeypointMatcher(parameters=MatchingParameters(descriptor_kind=DescriptorKind.FLOAT))
    pair = matcher.match(detector.detect(textured_image), detector.detect(warped_image))
    canvas = MatchDrawer(layout=layout, max_matches=20).draw(textured_image, warped_image, pair)
    height, width = textured_image.shape[:2]
    match layout:
        case SideBySideLayout.HORIZONTAL:
            assert canvas.shape == (height, width * 2, CHANNEL_COUNT)
        case SideBySideLayout.VERTICAL:
            assert canvas.shape == (height * 2, width, CHANNEL_COUNT)


def test_dense_flow_drawer_maps_direction_to_hue() -> None:
    flow = np.zeros((8, 8, 2), dtype=np.float32)
    flow[:, :, 0] = 5.0
    canvas = DenseFlowDrawer().draw(DenseFlowResult(flow=flow))
    assert canvas.shape == (8, 8, CHANNEL_COUNT)
    assert len(np.unique(canvas.reshape(-1, CHANNEL_COUNT), axis=0)) == 1


def test_dense_flow_drawer_handles_a_still_field() -> None:
    canvas = DenseFlowDrawer().draw(DenseFlowResult(flow=np.zeros((8, 8, 2), dtype=np.float32)))
    assert bool(np.all(canvas == 0))


def test_dense_flow_drawer_rejects_a_non_positive_scale() -> None:
    with pytest.raises(ValueError, match="max_magnitude must be positive"):
        DenseFlowDrawer(max_magnitude=0.0)


def test_sparse_flow_drawer_marks_tracks_and_losses(
    textured_image: ImageArray,
) -> None:
    result = SparseFlowResult(
        source_coordinates=np.array([[50.0, 50.0], [80.0, 80.0]]),
        target_coordinates=np.array([[60.0, 55.0], [80.0, 80.0]]),
        is_tracked=np.array([True, False]),
        errors=np.zeros(2),
    )
    canvas = SparseFlowDrawer(
        track_color=(0, 255, 0),
        lost_color=(0, 0, 255),
    ).draw(textured_image, result)
    assert canvas.shape == (*textured_image.shape[:2], CHANNEL_COUNT)
    assert bool(np.any(canvas[:, :, 1] == 255))
    assert bool(np.any(canvas[:, :, 2] == 255))


def test_sparse_flow_drawer_handles_an_empty_result(
    textured_image: ImageArray,
) -> None:
    canvas = SparseFlowDrawer().draw(textured_image, SparseFlowResult.empty())
    assert canvas.shape == (*textured_image.shape[:2], CHANNEL_COUNT)


def test_drawers_reject_a_non_positive_thickness() -> None:
    with pytest.raises(ValueError, match="thickness must be at least 1"):
        KeypointDrawer(thickness=0)
    with pytest.raises(ValueError, match="thickness must be at least 1"):
        MatchDrawer(thickness=0)
