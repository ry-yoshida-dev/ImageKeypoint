from __future__ import annotations

import cv2
import numpy as np
import pytest

from image_keypoint import (
    ArrayNormalizer,
    DenseFlowResult,
    FarnebackFlowProcessor,
    FarnebackParameters,
    ImageArray,
    ShiTomasiParameters,
    SiftParameters,
    SparseFlowAlgorithm,
    SparseFlowParameters,
    SparseFlowProcessor,
    SparseFlowResult,
)


def _as_bgr(image: ImageArray) -> ImageArray:
    return np.repeat(image[:, :, np.newaxis], 3, axis=2)


SHIFT_X = 6.0
SHIFT_Y = -4.0
BORDER = 40


@pytest.mark.parametrize("scale_factor", [1.0, 0.5])
def test_dense_flow_recovers_a_known_shift(
    scale_factor: float,
    textured_image: ImageArray,
    shifted_image: ImageArray,
) -> None:
    processor = FarnebackFlowProcessor(parameters=FarnebackParameters(scale_factor=scale_factor))
    result = processor.run(textured_image, shifted_image)
    assert result.flow.shape == (*textured_image.shape[:2], 2)
    interior = result.flow[BORDER:-BORDER, BORDER:-BORDER].reshape(-1, 2)
    assert float(np.median(interior[:, 0])) == pytest.approx(SHIFT_X, abs=0.5)
    assert float(np.median(interior[:, 1])) == pytest.approx(SHIFT_Y, abs=0.5)


def test_dense_flow_sampling_is_bilinear(
    textured_image: ImageArray,
    shifted_image: ImageArray,
) -> None:
    result = FarnebackFlowProcessor(parameters=FarnebackParameters()).run(
        textured_image, shifted_image
    )
    sampled = result.sample(np.array([[100.5, 80.5], [120.0, 90.0]], dtype=np.float32))
    assert sampled.shape == (2, 2)
    assert np.allclose(sampled[:, 0], SHIFT_X, atol=1.0)


def test_dense_flow_selection_gathers_a_region(
    textured_image: ImageArray,
    shifted_image: ImageArray,
) -> None:
    result = FarnebackFlowProcessor(parameters=FarnebackParameters()).run(
        textured_image, shifted_image
    )
    mask = np.zeros(textured_image.shape[:2], dtype=np.bool_)
    mask[100:110, 100:110] = True
    assert result.select(mask).shape == (100, 2)


def test_dense_flow_rejects_a_misshapen_mask(
    textured_image: ImageArray,
    shifted_image: ImageArray,
) -> None:
    result = FarnebackFlowProcessor(parameters=FarnebackParameters()).run(
        textured_image, shifted_image
    )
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
    processor = SparseFlowProcessor(
        parameters=SparseFlowParameters(
            algorithm=algorithm,
            scale_factor=scale_factor,
        ),
        detector=ShiTomasiParameters(max_keypoints=200).build_detector(),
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
    result = SparseFlowProcessor(parameters=SparseFlowParameters()).run(
        textured_image, shifted_image
    )
    assert result.source_coordinates.ndim == 2
    assert result.source_coordinates.shape[1] == 2
    assert result.is_tracked.dtype == np.bool_
    assert result.errors.ndim == 1


def test_supplied_keypoints_are_tracked_in_order(
    textured_image: ImageArray,
    shifted_image: ImageArray,
) -> None:
    points = np.array([[100.0, 100.0], [150.0, 120.0]], dtype=np.float32)
    result = SparseFlowProcessor(parameters=SparseFlowParameters()).run(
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
    processor = SparseFlowProcessor(
        parameters=SparseFlowParameters(),
        detector=SiftParameters(max_keypoints=100).build_detector(),
    )
    assert processor.run(textured_image, shifted_image).count == 100


def test_mask_restricts_seeded_keypoints(
    textured_image: ImageArray,
    shifted_image: ImageArray,
    left_half_mask: np.ndarray,
) -> None:
    result = SparseFlowProcessor(parameters=SparseFlowParameters()).run(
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
    result = SparseFlowProcessor(parameters=SparseFlowParameters()).run(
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
        source_coordinates=np.zeros((2, 2), dtype=np.float32),
        target_coordinates=np.zeros((2, 2), dtype=np.float32),
        is_tracked=np.array([True, True]),
        errors=np.array([0.1, 9.0]),
    )
    filtered = result.filtered_by_error(1.0)
    assert filtered.count == 2
    assert filtered.is_tracked.tolist() == [True, False]


def test_bounds_filtering_rejects_targets_outside_the_frame() -> None:
    result = SparseFlowResult(
        source_coordinates=np.zeros((2, 2), dtype=np.float32),
        target_coordinates=np.array([[5.0, 5.0], [-1.0, 5.0]]),
        is_tracked=np.array([True, True]),
        errors=np.zeros(2, dtype=np.float32),
    )
    assert result.filtered_by_bounds(height=10, width=10).is_tracked.tolist() == [
        True,
        False,
    ]


def test_tracked_drops_the_failures() -> None:
    result = SparseFlowResult(
        source_coordinates=np.zeros((3, 2), dtype=np.float32),
        target_coordinates=np.zeros((3, 2), dtype=np.float32),
        is_tracked=np.array([True, False, True]),
        errors=np.zeros(3, dtype=np.float32),
    )
    assert result.tracked().count == 2


def test_sparse_result_accepts_the_opencv_layout() -> None:
    result = SparseFlowResult(
        source_coordinates=np.zeros((3, 1, 2), dtype=np.float32),
        target_coordinates=np.zeros((3, 1, 2), dtype=np.float32),
        is_tracked=np.ones(3, dtype=np.bool_),
        errors=np.zeros(3, dtype=np.float32),
    )
    assert result.source_coordinates.shape == (3, 2)


def test_frames_must_share_a_shape(textured_image: ImageArray) -> None:
    processor = FarnebackFlowProcessor(parameters=FarnebackParameters())
    with pytest.raises(ValueError, match="same spatial shape"):
        processor.run(textured_image, textured_image[:100])


@pytest.mark.parametrize("algorithm", list(SparseFlowAlgorithm))
def test_prepared_frames_keep_the_input_channel_layout(
    algorithm: SparseFlowAlgorithm,
) -> None:
    processor = SparseFlowProcessor(parameters=SparseFlowParameters(algorithm=algorithm))
    colour = np.zeros((16, 16, 3), dtype=np.uint8)
    colour[:, :, 0] = 200
    colour[:, :, 2] = 40
    frames = processor.prepare(colour, colour)
    assert frames.source.shape == (16, 16, 3)
    assert int(frames.source[0, 0, 0]) != int(frames.source[0, 0, 2])
    assert processor.prepare(colour[:, :, 0], colour[:, :, 0]).source.ndim == 2


def test_lucas_kanade_reads_a_single_channel_frame(
    textured_image: ImageArray,
    shifted_image: ImageArray,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ranks: list[int] = []
    track = cv2.calcOpticalFlowPyrLK

    def counted(**arguments: object) -> object:
        prev_image = arguments["prevImg"]
        assert isinstance(prev_image, np.ndarray)
        ranks.append(prev_image.ndim)
        # The spy forwards OpenCV's keyword arguments unchanged, which no overload can express.
        return track(**arguments)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportUnknownVariableType, reportArgumentType]

    monkeypatch.setattr(cv2, "calcOpticalFlowPyrLK", counted)
    processor = SparseFlowProcessor(parameters=SparseFlowParameters())
    processor.run(_as_bgr(textured_image), _as_bgr(shifted_image))
    assert ranks == [2]


def test_prepared_frames_carry_the_input_resolution(
    textured_image: ImageArray,
    shifted_image: ImageArray,
) -> None:
    processor = SparseFlowProcessor(parameters=SparseFlowParameters(scale_factor=0.5))
    frames = processor.prepare(textured_image, shifted_image)
    height, width = textured_image.shape[:2]
    assert (frames.original_height, frames.original_width) == (height, width)
    assert frames.source.shape[:2] == (height // 2, width // 2)


def test_polar_matches_the_separate_properties() -> None:
    flow = np.array(
        [[[3.0, 4.0], [-1.0, 0.0]], [[0.0, -2.0], [0.0, 0.0]]],
        dtype=np.float32,
    )
    result = DenseFlowResult(flow=flow)
    polar = result.to_polar()
    assert np.allclose(polar.magnitudes, result.magnitudes)
    assert np.allclose(polar.angles, result.angles)
    assert np.allclose(polar.magnitudes[0, 0], 5.0)
    assert bool(np.all((polar.angles >= 0.0) & (polar.angles < 360.0)))


@pytest.mark.parametrize("is_color_input", [False, True])
def test_rlof_recovers_a_known_shift_from_either_channel_layout(
    is_color_input: bool,
    textured_image: ImageArray,
    shifted_image: ImageArray,
) -> None:
    source = _as_bgr(textured_image) if is_color_input else textured_image
    target = _as_bgr(shifted_image) if is_color_input else shifted_image
    processor = SparseFlowProcessor(
        parameters=SparseFlowParameters(algorithm=SparseFlowAlgorithm.RLOF)
    )
    result = processor.run(source, target)
    displacements = result.tracked().displacements
    assert result.tracked_count > 0
    assert float(np.median(displacements[:, 0])) == pytest.approx(SHIFT_X, abs=1.0)
    assert float(np.median(displacements[:, 1])) == pytest.approx(SHIFT_Y, abs=1.0)


def test_rlof_reads_a_grayscale_frame_without_a_colour_round_trip(
    textured_image: ImageArray,
    shifted_image: ImageArray,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    conversions: list[int] = []
    convert = cv2.cvtColor

    def counted(image: ImageArray, code: int) -> ImageArray:
        conversions.append(code)
        return ArrayNormalizer.to_image(convert(image, code))

    monkeypatch.setattr(cv2, "cvtColor", counted)
    processor = SparseFlowProcessor(
        parameters=SparseFlowParameters(algorithm=SparseFlowAlgorithm.RLOF)
    )
    processor.run(textured_image, shifted_image)
    assert conversions == [cv2.COLOR_GRAY2BGR, cv2.COLOR_GRAY2BGR]


def test_flow_results_are_read_only(
    textured_image: ImageArray,
    shifted_image: ImageArray,
) -> None:
    dense = FarnebackFlowProcessor(parameters=FarnebackParameters()).run(
        textured_image, shifted_image
    )
    with pytest.raises(ValueError, match="read-only"):
        dense.flow[0, 0, 0] = 0.0
    sparse = SparseFlowProcessor(parameters=SparseFlowParameters()).run(
        textured_image, shifted_image
    )
    with pytest.raises(ValueError, match="read-only"):
        sparse.source_coordinates[0, 0] = 0.0


def test_a_stored_field_keeps_its_derived_quantities_consistent() -> None:
    flow = np.zeros((4, 4, 2), dtype=np.float32)
    result = DenseFlowResult(flow=flow)
    assert float(result.magnitudes.sum()) == 0.0
    with pytest.raises(ValueError, match="read-only"):
        result.flow[0, 0, 0] = 100.0


def test_the_gaussian_window_changes_the_estimate_but_not_the_shift(
    textured_image: ImageArray,
    shifted_image: ImageArray,
) -> None:
    box, gaussian = (
        FarnebackFlowProcessor(
            parameters=FarnebackParameters(is_gaussian_window_used=is_gaussian, window_size=25)
        ).run(textured_image, shifted_image)
        for is_gaussian in (False, True)
    )
    assert not np.array_equal(box.flow, gaussian.flow)
    interior = gaussian.flow[BORDER:-BORDER, BORDER:-BORDER].reshape(-1, 2)
    assert np.allclose(np.median(interior, axis=0), (SHIFT_X, SHIFT_Y), atol=0.5)


def test_dense_mean_displacement_averages_each_component() -> None:
    flow = np.zeros((2, 2, 2), dtype=np.float32)
    flow[0, :, 0] = 4.0
    flow[1, 0, 1] = -8.0
    assert DenseFlowResult(flow=flow).mean_displacement.tolist() == [2.0, -2.0]


def test_dense_sampling_reads_x_then_y_between_pixels() -> None:
    rows, columns = np.mgrid[0:5, 0:7].astype(np.float32)
    result = DenseFlowResult(flow=np.stack([columns, 10.0 * rows], axis=-1))
    sampled = result.sample(np.array([[2.5, 1.0], [6.0, 3.5]], dtype=np.float32))
    assert np.allclose(sampled, [[2.5, 10.0], [6.0, 35.0]], atol=1e-4)


@pytest.mark.parametrize("count", [0, 1])
def test_dense_sampling_returns_one_row_per_position(count: int) -> None:
    result = DenseFlowResult(flow=np.full((3, 3, 2), 2.0, dtype=np.float32))
    sampled = result.sample(np.ones((count, 2), dtype=np.float32))
    assert sampled.tolist() == [[2.0, 2.0]] * count


def test_dense_sampling_rejects_misshapen_positions() -> None:
    result = DenseFlowResult(flow=np.zeros((3, 3, 2), dtype=np.float32))
    with pytest.raises(ValueError, match="coordinates must have shape"):
        result.sample(np.zeros((4, 3), dtype=np.float32))


def make_sparse_result() -> SparseFlowResult:
    """
    Two tracked keypoints that moved by (3, 4) and (9, 12), and a lost one.

    Returns
    -------
    SparseFlowResult
        Result with three rows.
    """
    return SparseFlowResult(
        source_coordinates=np.array([[0.0, 0.0], [1.0, 1.0], [5.0, 5.0]]),
        target_coordinates=np.array([[3.0, 4.0], [10.0, 13.0], [500.0, 5.0]]),
        is_tracked=np.array([True, True, False]),
        errors=np.array([0.5, 1.0, 2.0]),
    )


def test_sparse_statistics_describe_the_tracked_rows() -> None:
    result = make_sparse_result()
    assert result.magnitudes.tolist() == [5.0, 15.0, 495.0]
    assert result.mean_magnitude == 10.0
    assert result.mean_displacement.tolist() == [6.0, 8.0]
    assert result.displacement_deviation.tolist() == [3.0, 4.0]
    assert len(result) == 3
    assert bool(np.all(np.isnan(SparseFlowResult.empty().displacement_deviation)))


def test_sparse_scaling_scales_positions_only() -> None:
    result = make_sparse_result()
    scaled = result.scaled(2.0)
    assert scaled.source_coordinates.tolist() == [[0.0, 0.0], [2.0, 2.0], [10.0, 10.0]]
    assert scaled.target_coordinates.tolist() == [[6.0, 8.0], [20.0, 26.0], [1000.0, 10.0]]
    assert scaled.errors.tolist() == result.errors.tolist()
    assert result.scaled(1.0) is result
    with pytest.raises(ValueError, match="factor must be positive"):
        result.scaled(0.0)


def test_sparse_columns_must_agree() -> None:
    points, errors = np.zeros((2, 2), dtype=np.float32), np.zeros(2, dtype=np.float32)
    flags = np.ones(2, dtype=np.bool_)
    with pytest.raises(ValueError, match="same length"):
        SparseFlowResult(points, points[:1], flags, errors)
    with pytest.raises(ValueError, match="is_tracked must have length"):
        SparseFlowResult(points, points, flags[:1], errors)
    with pytest.raises(ValueError, match="errors must have length"):
        SparseFlowResult(points, points, flags, errors[:1])
    with pytest.raises(ValueError, match="source_coordinates must have shape"):
        SparseFlowResult(np.zeros((2, 3), dtype=np.float32), points, flags, errors)


def test_misshapen_seed_coordinates_are_rejected(textured_image: ImageArray) -> None:
    processor = SparseFlowProcessor(parameters=SparseFlowParameters())
    with pytest.raises(ValueError, match="source_coordinates must have shape"):
        processor.run(
            textured_image, textured_image, source_coordinates=np.zeros((2, 3), dtype=np.float32)
        )


def test_only_rlof_needs_colour() -> None:
    assert SparseFlowAlgorithm.RLOF.is_color_required
    assert not SparseFlowAlgorithm.PYRAMIDAL_LUCAS_KANADE.is_color_required


@pytest.mark.parametrize("shape", [(4,), (0, 5), (5, 0, 3), (2, 2, 3, 1)])
def test_an_image_without_pixels_or_of_another_rank_is_rejected(shape: tuple[int, ...]) -> None:
    image = np.zeros(shape, dtype=np.uint8)
    processor = FarnebackFlowProcessor(parameters=FarnebackParameters())
    with pytest.raises(ValueError, match="image must"):
        processor.run(image, image)
