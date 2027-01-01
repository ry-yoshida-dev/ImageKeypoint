from __future__ import annotations

import numpy as np
import pytest

from image_keypoint import Keypoint, KeypointArray


def make_array() -> KeypointArray:
    return KeypointArray.from_coordinates(
        np.array([[10.0, 20.0], [30.0, 40.0], [50.0, 60.0]]),
        responses=np.array([0.1, 0.9, 0.5]),
    )


def test_unmeasured_columns_are_nan() -> None:
    keypoints = KeypointArray.from_coordinates(np.zeros((2, 2)))
    assert np.all(np.isnan(keypoints.sizes))
    assert np.all(np.isnan(keypoints.angles))
    assert not keypoints.is_size_available
    assert not keypoints.is_angle_available


def test_accepts_opencv_corner_layout() -> None:
    keypoints = KeypointArray.from_coordinates(np.zeros((4, 1, 2), dtype=np.float32))
    assert keypoints.count == 4
    assert keypoints.coordinates.shape == (4, 2)


def test_rejects_misshapen_coordinates() -> None:
    with pytest.raises(ValueError, match="coordinates must have shape"):
        KeypointArray.from_coordinates(np.zeros((4, 3)))


def test_rejects_column_length_mismatch() -> None:
    with pytest.raises(ValueError, match="sizes must have length"):
        KeypointArray.from_coordinates(np.zeros((3, 2)), sizes=np.zeros(2))


def test_columns_are_float32_and_int32() -> None:
    keypoints = make_array()
    assert keypoints.coordinates.dtype == np.float32
    assert keypoints.sizes.dtype == np.float32
    assert keypoints.octaves.dtype == np.int32
    assert keypoints.class_ids.dtype == np.int32


def test_integer_index_returns_one_record() -> None:
    keypoint = make_array()[1]
    assert isinstance(keypoint, Keypoint)
    assert keypoint.x == 30.0
    assert keypoint.y == 40.0


def test_select_preserves_selector_order() -> None:
    selected = make_array().select(np.array([2, 0]))
    assert selected.coordinates.tolist() == [[50.0, 60.0], [10.0, 20.0]]


def test_boolean_selection_filters_rows() -> None:
    selected = make_array().select(np.array([True, False, True]))
    assert selected.count == 2


def test_scaled_multiplies_coordinates_and_sizes() -> None:
    keypoints = KeypointArray.from_coordinates(
        np.array([[10.0, 20.0]]),
        sizes=np.array([4.0]),
        angles=np.array([45.0]),
    )
    scaled = keypoints.scaled(2.0)
    assert scaled.coordinates.tolist() == [[20.0, 40.0]]
    assert scaled.sizes.tolist() == [8.0]
    assert scaled.angles.tolist() == [45.0]


def test_scaled_by_one_returns_same_instance() -> None:
    keypoints = make_array()
    assert keypoints.scaled(1.0) is keypoints


def test_scaled_rejects_non_positive_factor() -> None:
    with pytest.raises(ValueError, match="factor must be positive"):
        make_array().scaled(0.0)


def test_translated_shifts_positions_only() -> None:
    translated = make_array().translated(5.0, -5.0)
    assert translated.coordinates.tolist() == [
        [15.0, 15.0],
        [35.0, 35.0],
        [55.0, 55.0],
    ]


def test_within_mask_marks_allowed_pixels() -> None:
    mask = np.zeros((100, 100), dtype=np.uint8)
    mask[15:25, 5:15] = 1
    assert make_array().within_mask(mask).tolist() == [True, False, False]


def test_within_mask_excludes_out_of_bounds() -> None:
    mask = np.ones((30, 30), dtype=np.uint8)
    assert make_array().within_mask(mask).tolist() == [True, False, False]


def test_inside_bounds_uses_half_open_interval() -> None:
    keypoints = KeypointArray.from_coordinates(np.array([[0.0, 0.0], [10.0, 5.0]]))
    assert keypoints.inside_bounds(height=5, width=10).tolist() == [True, False]


def test_sorted_by_response_is_descending() -> None:
    assert make_array().sorted_by_response().responses.tolist() == pytest.approx(
        [0.9, 0.5, 0.1], abs=1e-6
    )


def test_unknown_responses_sort_last() -> None:
    keypoints = KeypointArray.from_coordinates(
        np.zeros((3, 2)),
        responses=np.array([np.nan, 1.0, 0.5]),
    )
    order = keypoints.response_order()
    assert order.tolist()[-1] == 0


def test_top_by_response_keeps_strongest() -> None:
    top = make_array().top_by_response(1)
    assert top.count == 1
    assert top.coordinates.tolist() == [[30.0, 40.0]]


def test_top_by_response_beyond_count_returns_same_instance() -> None:
    keypoints = make_array()
    assert keypoints.top_by_response(99) is keypoints


def test_structured_array_round_trip() -> None:
    keypoints = make_array()
    restored = KeypointArray.from_structured_array(keypoints.to_structured_array())
    assert np.array_equal(restored.coordinates, keypoints.coordinates)
    assert np.array_equal(restored.responses, keypoints.responses)


def test_concatenate_joins_in_order() -> None:
    joined = KeypointArray.concatenate([make_array(), make_array()])
    assert joined.count == 6


def test_concatenate_of_nothing_is_empty() -> None:
    assert KeypointArray.concatenate([]).is_empty


def test_empty_array_supports_every_operation() -> None:
    keypoints = KeypointArray.empty()
    assert keypoints.count == 0
    assert keypoints.is_empty
    assert keypoints.sorted_by_response().count == 0
    assert keypoints.within_mask(np.ones((5, 5), dtype=np.uint8)).tolist() == []
    assert keypoints.scaled(2.0).count == 0


def test_strongest_indices_matches_a_full_sort() -> None:
    rng = np.random.default_rng(5)
    responses = rng.random(400).astype(np.float32)
    keypoints = KeypointArray.from_coordinates(
        rng.random((400, 2)).astype(np.float32),
        responses=responses,
    )
    assert keypoints.strongest_indices(30).tolist() == keypoints.response_order()[:30].tolist()


def test_strongest_indices_honours_a_subset() -> None:
    responses = np.array([0.9, 0.8, 0.7, 0.6], dtype=np.float32)
    keypoints = KeypointArray.from_coordinates(
        np.zeros((4, 2), dtype=np.float32),
        responses=responses,
    )
    is_kept = np.array([False, True, True, True])
    assert keypoints.strongest_indices(2, is_kept).tolist() == [1, 2]
    assert keypoints.strongest_indices(10, is_kept).tolist() == [1, 2, 3]


def test_strongest_indices_breaks_ties_towards_the_lower_row() -> None:
    keypoints = KeypointArray.from_coordinates(
        np.zeros((5, 2), dtype=np.float32),
        responses=np.full(5, 0.5, dtype=np.float32),
    )
    assert keypoints.strongest_indices(3).tolist() == [0, 1, 2]


def test_strongest_indices_sorts_unknown_responses_last() -> None:
    responses = np.array([np.nan, 0.1, np.nan, 0.2], dtype=np.float32)
    keypoints = KeypointArray.from_coordinates(
        np.zeros((4, 2), dtype=np.float32),
        responses=responses,
    )
    assert keypoints.strongest_indices(2).tolist() == [3, 1]


def test_strongest_indices_never_returns_an_excluded_row() -> None:
    responses = np.array([np.nan, 5.0, np.nan], dtype=np.float32)
    keypoints = KeypointArray.from_coordinates(
        np.zeros((3, 2), dtype=np.float32),
        responses=responses,
    )
    is_kept = np.array([False, True, True])
    assert keypoints.strongest_indices(2, is_kept).tolist() == [1, 2]
    assert keypoints.strongest_indices(1, is_kept).tolist() == [1]


def test_strongest_indices_orders_a_subset_with_unknown_responses() -> None:
    responses = np.array([np.nan, 0.3, np.nan, 0.9, 0.1], dtype=np.float32)
    keypoints = KeypointArray.from_coordinates(
        np.zeros((5, 2), dtype=np.float32),
        responses=responses,
    )
    is_kept = np.array([True, False, True, True, True])
    assert keypoints.strongest_indices(5, is_kept).tolist() == [3, 4, 0, 2]


def test_array_valued_types_compare_by_identity() -> None:
    keypoints = make_array()
    alias = keypoints
    same_values = make_array()
    assert keypoints == alias
    assert keypoints != same_values
    assert isinstance(hash(keypoints), int)


def test_iteration_yields_the_records_in_order() -> None:
    records = list(make_array())
    assert [(record.x, record.y) for record in records] == [
        (10.0, 20.0),
        (30.0, 40.0),
        (50.0, 60.0),
    ]
    assert len(make_array()) == 3


def test_a_record_knows_which_attributes_were_measured() -> None:
    bare = Keypoint(x=1.5, y=2.0)
    assert not (bare.is_size_known or bare.is_angle_known or bare.is_response_known)
    assert bare.coordinates.tolist() == [1.5, 2.0]
    full = Keypoint(x=1.5, y=2.0, size=4.0, angle=0.0, response=0.0)
    assert full.is_size_known and full.is_angle_known and full.is_response_known


def test_structured_array_round_trip_keeps_every_column() -> None:
    keypoints = KeypointArray.from_coordinates(
        np.array([[1.0, 2.0], [3.0, 4.0]]),
        sizes=np.array([5.0, 6.0]),
        angles=np.array([7.0, 8.0]),
        responses=np.array([9.0, 10.0]),
        octaves=np.array([11, 12]),
        class_ids=np.array([13, 14]),
    )
    restored = KeypointArray.from_structured_array(keypoints.to_structured_array())
    assert restored[1] == Keypoint(3.0, 4.0, 6.0, 8.0, 10.0, 12, 14)
    joined = KeypointArray.concatenate([keypoints, restored])
    assert joined[3] == joined[1] == keypoints[1]


def test_malformed_input_is_rejected() -> None:
    keypoints = make_array()
    with pytest.raises(ValueError, match="records dtype"):
        KeypointArray.from_structured_array(np.zeros(2, dtype=np.float32))
    with pytest.raises(ValueError, match="mask must have shape"):
        keypoints.within_mask(np.ones((4, 4, 1), dtype=np.uint8))
    with pytest.raises(ValueError, match="count must not be negative"):
        keypoints.top_by_response(-1)
    with pytest.raises(ValueError, match="count must not be negative"):
        keypoints.strongest_indices(-1)
    with pytest.raises(ValueError, match="is_kept must have shape"):
        keypoints.strongest_indices(1, np.array([True]))
    with pytest.raises(ValueError, match="octaves must have length"):
        KeypointArray.from_coordinates(np.zeros((3, 2)), octaves=np.zeros(2, dtype=np.int32))


def test_asking_for_no_keypoints_returns_none() -> None:
    assert make_array().strongest_indices(0).tolist() == []
    assert make_array().top_by_response(0).is_empty
