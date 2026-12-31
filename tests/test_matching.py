from __future__ import annotations

import cv2
import numpy as np
import pytest

from image_keypoint import (
    BruteForceKnnSearcher,
    CrossCheckFilter,
    CrossCheckMethod,
    DescriptorKind,
    DistanceCalculator,
    DistanceMetric,
    FastParameters,
    GeometricModel,
    ImageArray,
    KeypointMatcher,
    KnnMatchArray,
    MatchArray,
    MatchingParameters,
    NumpyKnnSearcher,
    NumpySearchParameters,
    OrbParameters,
    SearchMethod,
    SearchMethodConfig,
    SiftParameters,
)

SIFT_DIMENSION = 128
BINARY_DIMENSION = 32


@pytest.fixture(scope="module")
def float_descriptors() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(17)
    query = (rng.random((60, SIFT_DIMENSION), dtype=np.float32) * 255).astype(np.float32)
    gallery = (rng.random((90, SIFT_DIMENSION), dtype=np.float32) * 255).astype(np.float32)
    return query, gallery


@pytest.fixture(scope="module")
def binary_descriptors() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(23)
    query = rng.integers(0, 256, (60, BINARY_DIMENSION), dtype=np.uint8)
    gallery = rng.integers(0, 256, (90, BINARY_DIMENSION), dtype=np.uint8)
    return query, gallery


def test_hamming_distances_are_exact(
    binary_descriptors: tuple[np.ndarray, np.ndarray],
) -> None:
    query, gallery = binary_descriptors
    computed = DistanceCalculator(metric=DistanceMetric.HAMMING).compute(query, gallery)
    expected = np.array(
        [
            [
                sum((int(a) ^ int(b)).bit_count() for a, b in zip(row, column, strict=True))
                for column in gallery
            ]
            for row in query
        ],
        dtype=np.float32,
    )
    assert np.array_equal(computed, expected)


def test_euclidean_distances_match_a_direct_computation(
    float_descriptors: tuple[np.ndarray, np.ndarray],
) -> None:
    query, gallery = float_descriptors
    computed = DistanceCalculator(metric=DistanceMetric.L2).compute(query, gallery)
    expected = np.linalg.norm(
        query[:, np.newaxis, :].astype(np.float64) - gallery[np.newaxis, :, :].astype(np.float64),
        axis=2,
    )
    assert np.allclose(computed, expected, rtol=1e-4, atol=1e-2)


def test_descriptor_widths_must_agree() -> None:
    calculator = DistanceCalculator(metric=DistanceMetric.L2)
    with pytest.raises(ValueError, match="same width"):
        calculator.compute(
            np.zeros((2, 4), dtype=np.float32),
            np.zeros((2, 5), dtype=np.float32),
        )


def test_exact_backends_agree(
    float_descriptors: tuple[np.ndarray, np.ndarray],
) -> None:
    query, gallery = float_descriptors
    opencv_result = BruteForceKnnSearcher(metric=DistanceMetric.L2).search(query, gallery, 2)
    numpy_result = NumpyKnnSearcher(
        metric=DistanceMetric.L2, parameters=NumpySearchParameters(block_size=16)
    ).search(query, gallery, 2)
    assert np.array_equal(opencv_result.gallery_indices, numpy_result.gallery_indices)
    assert np.allclose(opencv_result.distances, numpy_result.distances, rtol=1e-4)


def test_neighbors_are_ordered_by_distance(
    float_descriptors: tuple[np.ndarray, np.ndarray],
) -> None:
    query, gallery = float_descriptors
    neighbors = NumpyKnnSearcher(metric=DistanceMetric.L2).search(query, gallery, 4)
    assert bool(np.all(np.diff(neighbors.distances, axis=1) >= 0.0))


def test_block_size_does_not_change_the_result(
    float_descriptors: tuple[np.ndarray, np.ndarray],
) -> None:
    query, gallery = float_descriptors
    single = NumpyKnnSearcher(
        metric=DistanceMetric.L2, parameters=NumpySearchParameters(block_size=1)
    ).search(query, gallery, 2)
    whole = NumpyKnnSearcher(
        metric=DistanceMetric.L2, parameters=NumpySearchParameters(block_size=1024)
    ).search(query, gallery, 2)
    assert np.array_equal(single.gallery_indices, whole.gallery_indices)


def test_empty_query_yields_an_empty_result(
    float_descriptors: tuple[np.ndarray, np.ndarray],
) -> None:
    _, gallery = float_descriptors
    result = NumpyKnnSearcher(metric=DistanceMetric.L2).search(
        np.empty((0, SIFT_DIMENSION), dtype=np.float32), gallery, 2
    )
    assert len(result) == 0
    assert result.neighbor_count == 2


def test_gallery_smaller_than_k_yields_an_empty_result(
    float_descriptors: tuple[np.ndarray, np.ndarray],
) -> None:
    query, gallery = float_descriptors
    result = NumpyKnnSearcher(metric=DistanceMetric.L2).search(query, gallery[:1], 2)
    assert len(result) == 0


def test_ratio_test_keeps_only_distinctive_matches() -> None:
    neighbors = KnnMatchArray(
        query_indices=np.array([0, 1]),
        gallery_indices=np.array([[3, 4], [5, 6]]),
        distances=np.array([[1.0, 10.0], [9.0, 10.0]]),
    )
    kept = neighbors.apply_ratio_test(0.75)
    assert kept.query_indices.tolist() == [0]
    assert kept.gallery_indices.tolist() == [3]


def test_ratio_test_rejects_a_zero_second_distance() -> None:
    neighbors = KnnMatchArray(
        query_indices=np.array([0]),
        gallery_indices=np.array([[3, 4]]),
        distances=np.array([[0.0, 0.0]]),
    )
    assert len(neighbors.apply_ratio_test(0.75)) == 0


def test_ratio_test_needs_two_neighbors() -> None:
    neighbors = KnnMatchArray(
        query_indices=np.array([0]),
        gallery_indices=np.array([[3]]),
        distances=np.array([[1.0]]),
    )
    with pytest.raises(ValueError, match="neighbor_count >= 2"):
        neighbors.apply_ratio_test()


def test_cross_check_agrees_with_opencv(
    float_descriptors: tuple[np.ndarray, np.ndarray],
) -> None:
    query, gallery = float_descriptors
    matcher = KeypointMatcher(
        parameters=MatchingParameters(
            descriptor_kind=DescriptorKind.FLOAT,
            is_ratio_test_enabled=False,
            is_cross_check_enabled=True,
        )
    )
    ours = matcher.match_descriptors(query, gallery)
    expected = cv2.BFMatcher(cv2.NORM_L2, crossCheck=True).match(query, gallery)
    assert set(zip(ours.query_indices.tolist(), ours.gallery_indices.tolist(), strict=True)) == {
        (match.queryIdx, match.trainIdx) for match in expected
    }


def test_cross_check_consults_the_gallery_direction(
    float_descriptors: tuple[np.ndarray, np.ndarray],
) -> None:
    query, gallery = float_descriptors
    plain = KeypointMatcher(
        parameters=MatchingParameters(
            descriptor_kind=DescriptorKind.FLOAT,
            is_ratio_test_enabled=False,
        )
    ).match_descriptors(query, gallery)
    checked = KeypointMatcher(
        parameters=MatchingParameters(
            descriptor_kind=DescriptorKind.FLOAT,
            is_ratio_test_enabled=False,
            is_cross_check_enabled=True,
        )
    ).match_descriptors(query, gallery)
    kept = set(zip(checked.query_indices.tolist(), checked.gallery_indices.tolist(), strict=True))
    every = set(zip(plain.query_indices.tolist(), plain.gallery_indices.tolist(), strict=True))
    assert kept < every


def _ambiguous_from_the_gallery() -> tuple[np.ndarray, np.ndarray]:
    # Query 0 is close to gallery 0 and far from gallery 1, so it passes the ratio
    # test; query 1 is nearly as close to gallery 0, so seen from gallery 0 the two
    # queries are ambiguous.
    query = np.zeros((2, SIFT_DIMENSION), dtype=np.float32)
    gallery = np.zeros((2, SIFT_DIMENSION), dtype=np.float32)
    gallery[0, 0] = 1.0
    gallery[1, 1] = 10.0
    query[0, 0] = 1.1
    query[1, 0] = 0.9
    query[1, 2] = 0.03
    return (query, gallery)


@pytest.mark.parametrize(
    ("method", "expected"),
    [
        (CrossCheckMethod.MUTUAL_NEAREST, {(0, 0)}),
        (CrossCheckMethod.MUTUAL_RATIO_TEST, set[tuple[int, int]]()),
    ],
)
def test_mutual_ratio_test_rejects_a_match_ambiguous_from_the_gallery(
    method: CrossCheckMethod, expected: set[tuple[int, int]]
) -> None:
    query, gallery = _ambiguous_from_the_gallery()
    matcher = KeypointMatcher(
        parameters=MatchingParameters(
            descriptor_kind=DescriptorKind.FLOAT,
            ratio_threshold=0.8,
            is_cross_check_enabled=True,
            cross_check_method=method,
        )
    )
    matches = matcher.match_descriptors(query, gallery)
    assert (
        set(zip(matches.query_indices.tolist(), matches.gallery_indices.tolist(), strict=True))
        == expected
    )


def test_mutual_ratio_test_without_the_ratio_test_is_mutual_nearest(
    float_descriptors: tuple[np.ndarray, np.ndarray],
) -> None:
    query, gallery = float_descriptors
    results = [
        KeypointMatcher(
            parameters=MatchingParameters(
                descriptor_kind=DescriptorKind.FLOAT,
                is_ratio_test_enabled=False,
                is_cross_check_enabled=True,
                cross_check_method=method,
            )
        ).match_descriptors(query, gallery)
        for method in CrossCheckMethod
    ]
    for result in results[1:]:
        np.testing.assert_array_equal(result.query_indices, results[0].query_indices)
        np.testing.assert_array_equal(result.gallery_indices, results[0].gallery_indices)


def test_cross_check_filter_validates_its_ratio_threshold() -> None:
    searcher = MatchingParameters(descriptor_kind=DescriptorKind.FLOAT).build_searcher()
    with pytest.raises(ValueError, match="ratio_threshold"):
        _ = CrossCheckFilter(searcher=searcher, ratio_threshold=1.0)


def test_cross_check_survives_an_empty_match_set() -> None:
    matcher = KeypointMatcher(
        parameters=MatchingParameters(
            descriptor_kind=DescriptorKind.FLOAT,
            is_cross_check_enabled=True,
        )
    )
    matches = matcher.match_descriptors(
        np.empty((0, SIFT_DIMENSION), dtype=np.float32),
        np.empty((0, SIFT_DIMENSION), dtype=np.float32),
    )
    assert matches.is_empty


def test_unique_by_query_keeps_the_closest_per_query() -> None:
    matches = MatchArray(
        query_indices=np.array([0, 0, 1]),
        gallery_indices=np.array([5, 6, 5]),
        distances=np.array([1.0, 0.5, 2.0]),
    )
    unique = matches.unique_by_query()
    assert unique.gallery_indices.tolist() == [6, 5]


def test_sorted_by_distance_is_ascending() -> None:
    matches = MatchArray(
        query_indices=np.array([0, 1, 2]),
        gallery_indices=np.array([0, 1, 2]),
        distances=np.array([3.0, 1.0, 2.0]),
    )
    assert matches.sorted_by_distance().distances.tolist() == [1.0, 2.0, 3.0]


def test_column_lengths_must_agree() -> None:
    with pytest.raises(ValueError, match="same length"):
        MatchArray(
            query_indices=np.array([0, 1]),
            gallery_indices=np.array([0]),
            distances=np.array([1.0]),
        )


def test_matching_parameters_reject_an_unmatchable_kind() -> None:
    with pytest.raises(ValueError, match="cannot be matched"):
        MatchingParameters(descriptor_kind=DescriptorKind.NONE)


def test_ratio_test_requires_enough_neighbors() -> None:
    with pytest.raises(ValueError, match="neighbor_count >= 2"):
        MatchingParameters(descriptor_kind=DescriptorKind.FLOAT, neighbor_count=1)


def test_matcher_rejects_a_descriptor_kind_mismatch(
    textured_image: ImageArray,
) -> None:
    result = OrbParameters().build_detector().detect(textured_image)
    matcher = KeypointMatcher(parameters=MatchingParameters(descriptor_kind=DescriptorKind.FLOAT))
    with pytest.raises(ValueError, match="binary descriptors"):
        matcher.match(result, result)


def test_matcher_rejects_a_detector_without_descriptors(
    textured_image: ImageArray,
) -> None:
    result = FastParameters().build_detector().detect(textured_image)
    matcher = KeypointMatcher(parameters=MatchingParameters(descriptor_kind=DescriptorKind.BINARY))
    with pytest.raises(ValueError, match="carries no descriptors"):
        matcher.match(result, result)


@pytest.mark.parametrize(
    "is_query_empty",
    [True, False],
    ids=["empty_query", "empty_gallery"],
)
def test_matcher_accepts_a_side_that_detected_nothing(
    is_query_empty: bool,
    textured_image: ImageArray,
) -> None:
    detector = OrbParameters().build_detector()
    detected = detector.detect(textured_image)
    nothing = detector.detect(np.zeros_like(textured_image))
    assert nothing.is_empty
    matcher = KeypointMatcher(parameters=MatchingParameters(descriptor_kind=DescriptorKind.BINARY))
    query, gallery = (nothing, detected) if is_query_empty else (detected, nothing)
    matched = matcher.match(query, gallery)
    assert matched.matches.is_empty
    assert (len(matched.query), len(matched.gallery)) == (len(query), len(gallery))


@pytest.mark.parametrize("method", list(SearchMethod), ids=lambda method: method.value)
def test_matching_recovers_the_true_homography(
    method: SearchMethod,
    textured_image: ImageArray,
    warped_image: ImageArray,
    true_homography: np.ndarray,
) -> None:
    detector = SiftParameters(max_keypoints=600).build_detector()
    matcher = KeypointMatcher(
        parameters=MatchingParameters(
            descriptor_kind=DescriptorKind.FLOAT,
            search=SearchMethodConfig(method),
        )
    )
    matched = matcher.match(detector.detect(textured_image), detector.detect(warped_image))
    inliers = matched.filter_outliers(model=GeometricModel.HOMOGRAPHY)
    assert len(inliers) >= 50

    projected = cv2.perspectiveTransform(
        inliers.query_coordinates.reshape(-1, 1, 2).astype(np.float64),
        true_homography,
    ).reshape(-1, 2)
    error = np.linalg.norm(projected - inliers.gallery_coordinates, axis=1)
    assert float(np.median(error)) < 2.0


def test_estimation_returns_a_usable_matrix(
    textured_image: ImageArray,
    warped_image: ImageArray,
    true_homography: np.ndarray,
) -> None:
    detector = SiftParameters(max_keypoints=600).build_detector()
    matcher = KeypointMatcher(parameters=MatchingParameters(descriptor_kind=DescriptorKind.FLOAT))
    matched = matcher.match(detector.detect(textured_image), detector.detect(warped_image))
    estimation = matched.estimate_geometry(model=GeometricModel.HOMOGRAPHY)
    assert estimation.inlier_ratio > 0.5
    normalized = estimation.matrix / estimation.matrix[2, 2]
    expected = true_homography / true_homography[2, 2]
    assert np.allclose(normalized, expected, atol=0.5)


def test_outlier_filtering_needs_enough_matches(
    textured_image: ImageArray,
) -> None:
    detector = SiftParameters(max_keypoints=600).build_detector()
    matcher = KeypointMatcher(parameters=MatchingParameters(descriptor_kind=DescriptorKind.FLOAT))
    matched = matcher.match(detector.detect(textured_image), detector.detect(textured_image))
    with pytest.raises(ValueError, match="at least 4 correspondences"):
        matched.top_by_distance(3).filter_outliers(model=GeometricModel.HOMOGRAPHY)


def test_matched_detections_rejects_out_of_range_indices(
    textured_image: ImageArray,
) -> None:
    from image_keypoint import MatchedDetections

    result = SiftParameters().build_detector().detect(textured_image)
    with pytest.raises(ValueError, match="match indices must lie"):
        MatchedDetections(
            query=result,
            gallery=result,
            matches=MatchArray(
                query_indices=np.array([len(result)]),
                gallery_indices=np.array([0]),
                distances=np.array([1.0]),
            ),
        )


def test_matched_detections_coordinates_are_gathered_by_index(
    textured_image: ImageArray,
    warped_image: ImageArray,
) -> None:
    detector = SiftParameters(max_keypoints=200).build_detector()
    query, gallery = detector.detect(textured_image), detector.detect(warped_image)
    matcher = KeypointMatcher(parameters=MatchingParameters(descriptor_kind=DescriptorKind.FLOAT))
    matched = matcher.match(query, gallery)
    assert matched.query_coordinates.shape == (len(matched), 2)
    assert np.array_equal(
        matched.query_coordinates,
        query.keypoints.coordinates[matched.matches.query_indices],
    )
    assert matched.displacements.shape == (len(matched), 2)


def test_empty_descriptors_produce_no_matches() -> None:
    matcher = KeypointMatcher(parameters=MatchingParameters(descriptor_kind=DescriptorKind.FLOAT))
    matches = matcher.match_descriptors(
        np.empty((0, SIFT_DIMENSION), dtype=np.float32),
        np.empty((0, SIFT_DIMENSION), dtype=np.float32),
    )
    assert matches.is_empty
    assert np.isnan(matches.mean_distance)


def test_top_by_distance_matches_a_full_sort() -> None:
    rng = np.random.default_rng(9)
    matches = MatchArray(
        query_indices=np.arange(300, dtype=np.int32),
        gallery_indices=np.arange(300, dtype=np.int32),
        distances=rng.random(300).astype(np.float32),
    )
    expected = np.argsort(matches.distances, kind="stable")[:25]
    assert matches.top_by_distance(25).query_indices.tolist() == (
        matches.query_indices[expected].tolist()
    )


def test_top_by_distance_breaks_ties_towards_the_lower_row() -> None:
    matches = MatchArray(
        query_indices=np.arange(5, dtype=np.int32),
        gallery_indices=np.arange(5, dtype=np.int32),
        distances=np.full(5, 2.0, dtype=np.float32),
    )
    assert matches.top_by_distance(3).query_indices.tolist() == [0, 1, 2]


def test_gallery_projection_is_reused_across_blocks(
    binary_descriptors: tuple[np.ndarray, np.ndarray],
) -> None:
    query, gallery = binary_descriptors
    blocked = NumpyKnnSearcher(
        metric=DistanceMetric.HAMMING, parameters=NumpySearchParameters(block_size=7)
    ).search(query, gallery, 2)
    whole = NumpyKnnSearcher(
        metric=DistanceMetric.HAMMING, parameters=NumpySearchParameters(block_size=10_000)
    ).search(query, gallery, 2)
    assert np.array_equal(blocked.gallery_indices, whole.gallery_indices)
    assert np.array_equal(blocked.distances, whole.distances)


def test_projected_gallery_gives_the_same_distances(
    float_descriptors: tuple[np.ndarray, np.ndarray],
) -> None:
    query, gallery = float_descriptors
    calculator = DistanceCalculator(metric=DistanceMetric.L2)
    direct = calculator.compute(query, gallery)
    against = calculator.compute_against(query, calculator.project(gallery))
    assert np.allclose(direct, against)


def test_value_types_holding_arrays_compare_by_identity() -> None:
    matches = MatchArray.empty()
    alias = matches
    assert matches == alias
    assert matches != MatchArray.empty()
    assert isinstance(hash(matches), int)


@pytest.mark.parametrize(
    ("is_ratio_test_enabled", "expected"),
    [(True, 4), (False, 1)],
)
def test_only_the_neighbors_the_pipeline_reads_are_retrieved(
    is_ratio_test_enabled: bool,
    expected: int,
) -> None:
    parameters = MatchingParameters(
        descriptor_kind=DescriptorKind.FLOAT,
        neighbor_count=4,
        is_ratio_test_enabled=is_ratio_test_enabled,
    )
    assert parameters.required_neighbor_count == expected


def test_matching_without_the_ratio_test_keeps_every_nearest_neighbor(
    float_descriptors: tuple[np.ndarray, np.ndarray],
) -> None:
    query, gallery = float_descriptors
    matches = KeypointMatcher(
        parameters=MatchingParameters(
            descriptor_kind=DescriptorKind.FLOAT,
            neighbor_count=4,
            is_ratio_test_enabled=False,
        )
    ).match_descriptors(query, gallery)
    expected = cv2.BFMatcher(cv2.NORM_L2).match(query, gallery)
    assert matches.count == query.shape[0]
    assert set(
        zip(matches.query_indices.tolist(), matches.gallery_indices.tolist(), strict=True)
    ) == {(match.queryIdx, match.trainIdx) for match in expected}
