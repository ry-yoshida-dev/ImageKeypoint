from __future__ import annotations

import numpy as np
import pytest

from image_keypoint import (
    Color,
    DenseFlowDrawer,
    DenseFlowResult,
    DescriptorKind,
    DetectionMethod,
    DetectionResult,
    ImageArray,
    KeypointArray,
    KeypointDrawer,
    KeypointMatcher,
    MatchArray,
    MatchDrawer,
    MatchedDetections,
    MatchingParameters,
    SideBySideLayout,
    SiftParameters,
    SparseFlowDrawer,
    SparseFlowResult,
)

CHANNEL_COUNT = 3


def test_keypoint_drawer_returns_a_colour_copy(textured_image: ImageArray) -> None:
    keypoints = SiftParameters(max_keypoints=30).build_detector().detect(textured_image).keypoints
    canvas = KeypointDrawer().draw(textured_image, keypoints)
    assert canvas.shape == (*textured_image.shape[:2], CHANNEL_COUNT)
    assert canvas.dtype == np.uint8
    assert textured_image.ndim == 2


def test_keypoint_drawer_marks_the_image(textured_image: ImageArray) -> None:
    keypoints = KeypointArray.from_coordinates(np.array([[100.0, 80.0]]), sizes=np.array([20.0]))
    canvas = KeypointDrawer(color=Color(red=255, green=0, blue=0)).draw(textured_image, keypoints)
    assert bool(np.any(canvas[:, :, 2] == 255))


def test_keypoint_drawer_handles_an_empty_array(textured_image: ImageArray) -> None:
    canvas = KeypointDrawer().draw(textured_image, KeypointArray.empty())
    assert canvas.shape == (*textured_image.shape[:2], CHANNEL_COUNT)


@pytest.mark.parametrize("layout", list(SideBySideLayout), ids=lambda layout: layout.value)
def test_match_drawer_composes_both_images(
    layout: SideBySideLayout,
    textured_image: ImageArray,
    warped_image: ImageArray,
) -> None:
    detector = SiftParameters(max_keypoints=200).build_detector()
    matcher = KeypointMatcher(parameters=MatchingParameters(descriptor_kind=DescriptorKind.FLOAT))
    matched = matcher.match(detector.detect(textured_image), detector.detect(warped_image))
    canvas = MatchDrawer(layout=layout, max_matches=20).draw(textured_image, warped_image, matched)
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
        errors=np.zeros(2, dtype=np.float32),
    )
    canvas = SparseFlowDrawer(
        track_color=Color(red=0, green=255, blue=0),
        lost_color=Color(red=255, green=0, blue=0),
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


def test_color_reaches_opencv_in_blue_green_red_order() -> None:
    assert Color(red=1, green=2, blue=3).to_bgr() == (3, 2, 1)


def test_color_rejects_a_channel_outside_eight_bits() -> None:
    with pytest.raises(ValueError, match="green must lie in"):
        Color(red=0, green=256, blue=0)


def blank(height: int = 40, width: int = 60) -> ImageArray:
    return np.zeros((height, width), dtype=np.uint8)


def drawn_extent(canvas: ImageArray) -> tuple[int, int, int, int]:
    """
    Find the box around the pixels that are not black.

    Returns
    -------
    tuple[int, int, int, int]
        First and last column, then first and last row.
    """
    rows, columns = np.nonzero(canvas.any(axis=2))
    column_list: list[int] = columns.tolist()
    row_list: list[int] = rows.tolist()
    return min(column_list), max(column_list), min(row_list), max(row_list)


@pytest.mark.parametrize(
    ("drawer", "size", "radius"),
    [
        (KeypointDrawer(is_angle_drawn=False), 20.0, 10),
        (KeypointDrawer(is_angle_drawn=False, is_size_drawn=False, fallback_radius=5), 20.0, 5),
        (KeypointDrawer(is_angle_drawn=False, fallback_radius=4), np.nan, 4),
        (KeypointDrawer(is_angle_drawn=False), 0.0, 1),
    ],
    ids=["size", "size_ignored", "size_unknown", "size_zero"],
)
def test_a_keypoint_is_circled_at_half_its_size(
    drawer: KeypointDrawer, size: float, radius: int
) -> None:
    keypoints = KeypointArray.from_coordinates(np.array([[30.0, 15.0]]), sizes=np.array([size]))
    canvas = drawer.draw(blank(), keypoints)
    expected = (30 - radius, 30 + radius, 15 - radius, 15 + radius)
    assert drawn_extent(canvas) == expected


def test_the_orientation_points_along_the_angle() -> None:
    keypoints = KeypointArray.from_coordinates(
        np.array([[30.0, 15.0]]), sizes=np.array([20.0]), angles=np.array([90.0])
    )
    canvas = KeypointDrawer().draw(blank(), keypoints)
    # Angles turn from x towards y, which points down in an image.
    assert bool(np.all(canvas[15:26, 30, 1] == 255))
    assert not canvas[7:15, 30].any()


@pytest.mark.parametrize(
    ("layout", "finish"),
    [(SideBySideLayout.HORIZONTAL, (60 + 5, 10)), (SideBySideLayout.VERTICAL, (5, 40 + 10))],
)
@pytest.mark.parametrize("is_point_drawn", [True, False])
def test_a_match_ends_on_its_gallery_keypoint(
    layout: SideBySideLayout, finish: tuple[int, int], is_point_drawn: bool
) -> None:
    query, gallery = (
        DetectionResult(
            DetectionMethod.FAST, KeypointArray.from_coordinates(np.array([point])), None
        )
        for point in ([20.0, 30.0], [5.0, 10.0])
    )
    matched = MatchedDetections(
        query, gallery, MatchArray(np.array([0]), np.array([0]), np.array([0.0]))
    )
    drawer = MatchDrawer(layout=layout, is_point_drawn=is_point_drawn)
    canvas = drawer.draw(blank(), blank(20, 30), matched)
    color = drawer.point_color if is_point_drawn else drawer.line_color
    for column, row in ((20, 30), finish):
        assert tuple(canvas[row, column].tolist()) == color.to_bgr()
    radius = drawer.point_radius if is_point_drawn else 0
    columns, rows = sorted((20, finish[0])), sorted((30, finish[1]))
    assert drawn_extent(canvas) == (
        columns[0] - radius,
        columns[1] + radius,
        rows[0] - radius,
        rows[1] + radius,
    )


@pytest.mark.parametrize("size", [1, 2])
@pytest.mark.parametrize(
    ("max_magnitude", "value"), [(None, 255), (10.0, 127), (2.0, 255)], ids=str
)
def test_dense_flow_brightness_is_relative_to_the_reference(
    size: int, max_magnitude: float | None, value: int
) -> None:
    flow = np.zeros((1, size, 2), dtype=np.float32)
    flow[0, 0, 0] = 5.0
    canvas = DenseFlowDrawer(max_magnitude=max_magnitude).draw(DenseFlowResult(flow=flow))
    # Motion to the right has hue 0, which is red.
    assert canvas[0, 0].tolist() == [0, 0, value]


def test_sparse_flow_drawer_magnifies_and_can_leave_out_the_losses() -> None:
    result = SparseFlowResult(
        source_coordinates=np.array([[10.0, 20.0], [50.0, 35.0]]),
        target_coordinates=np.array([[15.0, 20.0], [50.0, 35.0]]),
        is_tracked=np.array([True, False]),
        errors=np.zeros(2, dtype=np.float32),
    )
    canvas = SparseFlowDrawer(magnification=4.0, is_lost_drawn=False).draw(blank(), result)
    left, right, _, _ = drawn_extent(canvas)
    assert (left, right) == (10, 30)
    assert not canvas[30:].any()
