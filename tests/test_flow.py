from __future__ import annotations

import numpy as np
import pytest

from image_keypoint import (
    DenseFlowResult,
    DetectionMethod,
    DetectionParameters,
    FarnebackFlow,
    FarnebackParameters,
    ImageArray,
    ShiTomasiParameters,
    SparseFlow,
    SparseFlowAlgorithm,
    SparseFlowParameters,
    SparseFlowResult,
)

SHIFT_X = 6.0
SHIFT_Y = -4.0
BORDER = 40


@pytest.mark.parametrize("scale_factor", [1.0, 0.5])
def test_dense_flow_recovers_a_known_shift(
    scale_factor: float,
    textured_image: ImageArray,
    shifted_image: ImageArray,
) -> None:
    processor = FarnebackFlow(parameters=FarnebackParameters(scale_factor=scale_factor))
    result = processor.run(textured_image, shifted_image)
    assert result.flow.shape == (*textured_image.shape[:2], 2)
    interior = result.flow[BORDER:-BORDER, BORDER:-BORDER].reshape(-1, 2)
    assert float(np.median(interior[:, 0])) == pytest.approx(SHIFT_X, abs=0.5)
    assert float(np.median(interior[:, 1])) == pytest.approx(SHIFT_Y, abs=0.5)


def test_dense_flow_sampling_is_bilinear(
    textured_image: ImageArray,
    shifted_image: ImageArray,
) -> None:
    result = FarnebackFlow(parameters=FarnebackParameters()).run(textured_image, shifted_image)
    sampled = result.sample(np.array([[100.5, 80.5], [120.0, 90.0]], dtype=np.float32))
    assert sampled.shape == (2, 2)
    assert np.allclose(sampled[:, 0], SHIFT_X, atol=1.0)


def test_dense_flow_selection_gathers_a_region(
    textured_image: ImageArray,
    shifted_image: ImageArray,
) -> None:
    result = FarnebackFlow(parameters=FarnebackParameters()).run(textured_image, shifted_image)
    mask = np.zeros(textured_image.shape[:2], dtype=np.bool_)
    mask[100:110, 100:110] = True
    assert result.select(mask).shape == (100, 2)


def test_dense_flow_rejects_a_misshapen_mask(
    textured_image: ImageArray,
    shifted_image: ImageArray,
) -> None:
    result = FarnebackFlow(parameters=FarnebackParameters()).run(textured_image, shifted_image)
    with pytest.raises(ValueError, match="mask must have shape"):
        result.select(np.zeros((4, 4), dtype=np.bool_))


def test_resizing_rescales_the_vectors() -> None:
    flow = np.zeros((10, 20, 2), dtype=np.float32)
    flow[:, :, 0] = 2.0
    flow[:, :, 1] = 3.0
    resized = DenseFlowResult(flow=flow).resized_to(height=20, width=40)
    assert resized.flow.shape == (20, 40, 2)
    assert float(np.mean(resized.horizontal)) == pytest.approx(4.0, abs=1e-3)
    assert float(np.mean(resized.vertical)) == pytest.approx(6.0, abs=1e-3)


def test_resizing_to_the_same_shape_returns_the_same_instance() -> None:
    result = DenseFlowResult(flow=np.zeros((4, 4, 2), dtype=np.float32))
    assert result.resized_to(height=4, width=4) is result


def test_angles_stay_below_a_full_turn() -> None:
    flow = np.zeros((1, 3, 2), dtype=np.float32)
    flow[0, :, 0] = [1.0, 1.0, 1.0]
    flow[0, :, 1] = [-1e-8, -1e-6, -1e-4]
    angles = DenseFlowResult(flow=flow).angles
    assert bool(np.all(angles >= 0.0))
    assert bool(np.all(angles < 360.0))


def test_dense_result_rejects_a_misshapen_field() -> None:
    with pytest.raises(ValueError, match="flow must have shape"):
        DenseFlowResult(flow=np.zeros((4, 4), dtype=np.float32))


@pytest.mark.parametrize("algorithm", list(SparseFlowAlgorithm), ids=lambda a: a.value)
@pytest.mark.parametrize("scale_factor", [1.0, 0.5])
def test_sparse_flow_recovers_a_known_shift(
    algorithm: SparseFlowAlgorithm,
    scale_factor: float,
    textured_image: ImageArray,
    shifted_image: ImageArray,
) -> None:
    processor = SparseFlow(
        parameters=SparseFlowParameters(
            algorithm=algorithm,
            scale_factor=scale_factor,
        ),
        detector=ShiTomasiParameters(max_corners=200).build_detector(),
    )
    result = processor.run(textured_image, shifted_image)
    assert result.tracked_count > 0
    median = result.median_displacement
    assert float(median[0]) == pytest.approx(SHIFT_X, abs=0.5)
    assert float(median[1]) == pytest.approx(SHIFT_Y, abs=0.5)


def test_sparse_coordinates_use_two_dimensional_shape(
    textured_image: ImageArray,
    shifted_image: ImageArray,
) -> None:
    result = SparseFlow(parameters=SparseFlowParameters()).run(textured_image, shifted_image)
    assert result.source_coordinates.ndim == 2
    assert result.source_coordinates.shape[1] == 2
    assert result.is_tracked.dtype == np.bool_
    assert result.errors.ndim == 1


def test_supplied_keypoints_are_tracked_in_order(
    textured_image: ImageArray,
    shifted_image: ImageArray,
) -> None:
    points = np.array([[100.0, 100.0], [150.0, 120.0]], dtype=np.float32)
    result = SparseFlow(parameters=SparseFlowParameters()).run(
        textured_image,
        shifted_image,
        source_coordinates=points,
    )
    assert result.count == 2
    assert np.allclose(result.source_coordinates, points)


def test_any_detector_can_seed_the_tracker(
    textured_image: ImageArray,
    shifted_image: ImageArray,
) -> None:
    processor = SparseFlow(
        parameters=SparseFlowParameters(),
        detector=DetectionParameters(
            method=DetectionMethod.SIFT,
            max_keypoints=100,
        ).build_detector(),
    )
    assert processor.run(textured_image, shifted_image).count == 100


def test_mask_restricts_seeded_keypoints(
    textured_image: ImageArray,
    shifted_image: ImageArray,
    left_half_mask: np.ndarray,
) -> None:
    result = SparseFlow(parameters=SparseFlowParameters()).run(
        textured_image,
        shifted_image,
        mask=left_half_mask,
    )
    assert result.count > 0
    assert bool(np.all(result.source_coordinates[:, 0] < textured_image.shape[1] / 2))


def test_no_keypoints_yields_an_empty_result(
    textured_image: ImageArray,
    shifted_image: ImageArray,
) -> None:
    result = SparseFlow(parameters=SparseFlowParameters()).run(
        textured_image,
        shifted_image,
        source_coordinates=np.empty((0, 2), dtype=np.float32),
    )
    assert result.count == 0
    assert result.tracked_count == 0


def test_statistics_of_an_empty_result_are_not_a_number() -> None:
    result = SparseFlowResult.empty()
    assert np.all(np.isnan(result.mean_displacement))
    assert np.all(np.isnan(result.median_displacement))
    assert np.isnan(result.mean_magnitude)
    assert np.isnan(result.tracked_ratio)


def test_statistics_ignore_untracked_rows() -> None:
    result = SparseFlowResult(
        source_coordinates=np.array([[0.0, 0.0], [0.0, 0.0]]),
        target_coordinates=np.array([[2.0, 0.0], [100.0, 0.0]]),
        is_tracked=np.array([True, False]),
        errors=np.array([0.1, 9.0]),
    )
    assert float(result.mean_displacement[0]) == pytest.approx(2.0)
    assert result.tracked_count == 1
    assert result.tracked_ratio == pytest.approx(0.5)


def test_error_filtering_tightens_the_status_without_dropping_rows() -> None:
    result = SparseFlowResult(
        source_coordinates=np.zeros((2, 2)),
        target_coordinates=np.zeros((2, 2)),
        is_tracked=np.array([True, True]),
        errors=np.array([0.1, 9.0]),
    )
    filtered = result.filtered_by_error(1.0)
    assert filtered.count == 2
    assert filtered.is_tracked.tolist() == [True, False]


def test_bounds_filtering_rejects_targets_outside_the_frame() -> None:
    result = SparseFlowResult(
        source_coordinates=np.zeros((2, 2)),
        target_coordinates=np.array([[5.0, 5.0], [-1.0, 5.0]]),
        is_tracked=np.array([True, True]),
        errors=np.zeros(2),
    )
    assert result.filtered_by_bounds(height=10, width=10).is_tracked.tolist() == [
        True,
        False,
    ]


def test_tracked_drops_the_failures() -> None:
    result = SparseFlowResult(
        source_coordinates=np.zeros((3, 2)),
        target_coordinates=np.zeros((3, 2)),
        is_tracked=np.array([True, False, True]),
        errors=np.zeros(3),
    )
    assert result.tracked().count == 2


def test_sparse_result_accepts_the_opencv_layout() -> None:
    result = SparseFlowResult(
        source_coordinates=np.zeros((3, 1, 2), dtype=np.float32),
        target_coordinates=np.zeros((3, 1, 2), dtype=np.float32),
        is_tracked=np.ones(3, dtype=np.bool_),
        errors=np.zeros(3),
    )
    assert result.source_coordinates.shape == (3, 2)


def test_frames_must_share_a_shape(textured_image: ImageArray) -> None:
    processor = FarnebackFlow(parameters=FarnebackParameters())
    with pytest.raises(ValueError, match="same spatial shape"):
        processor.run(textured_image, textured_image[:100])
