from __future__ import annotations

import cv2
import numpy as np
import pytest

from image_keypoint import (
    BruteForceKnnSearcher,
    CrossCheckFilter,
    CrossCheckMethod,
    DescriptorKind,
    DetectionMethod,
    DetectionResult,
    DistanceCalculator,
    DistanceMetric,
    FastParameters,
    GeometricEstimation,
    GeometricModel,
    GeometricModelFitter,
    ImageArray,
    KeypointArray,
    KeypointMatcher,
    KnnMatchArray,
    MatchArray,
    MatchedDetections,
    MatchingParameters,
    NumpyKnnSearcher,
    NumpySearchParameters,
    OrbParameters,
    RobustEstimator,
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


def test_ratio_threshold_must_lie_inside_the_unit_interval() -> None:
    neighbors = KnnMatchArray(np.array([0]), np.array([[3, 4]]), np.array([[1.0, 10.0]]))
    for threshold in (0.0, 1.0):
        with pytest.raises(ValueError, match="threshold must lie"):
            neighbors.apply_ratio_test(threshold)


def test_neighbor_columns_must_agree() -> None:
    queries, neighbors = np.array([0, 1]), np.array([[0, 1], [1, 0]])
    with pytest.raises(ValueError, match="gallery_indices must have shape"):
        KnnMatchArray(queries, queries, queries)
    with pytest.raises(ValueError, match="same shape"):
        KnnMatchArray(queries, neighbors, neighbors[:, :1])
    with pytest.raises(ValueError, match="one entry per row"):
        KnnMatchArray(queries[:1], neighbors, neighbors)
    with pytest.raises(ValueError, match="neighbor_count must be at least 1"):
        KnnMatchArray.empty(neighbor_count=0)


def test_selecting_neighbors_keeps_the_columns_together() -> None:
    neighbors = KnnMatchArray(
        query_indices=np.array([0, 1]),
        gallery_indices=np.array([[3, 4], [5, 6]]),
        distances=np.array([[1.0, 2.0], [3.0, 4.0]]),
    ).select(np.array([1]))
    assert neighbors.best().gallery_indices.tolist() == [5]
    assert (neighbors.query_indices.tolist(), neighbors.distances.tolist()) == ([1], [[3.0, 4.0]])
    assert not neighbors.is_empty
    assert neighbors.select(np.array([False])).is_empty


def test_match_filters_keep_the_expected_rows() -> None:
    matches = MatchArray(
        query_indices=np.array([0, 1, 2, 3]),
        gallery_indices=np.array([7, 8, 7, 8]),
        distances=np.array([4.0, 1.0, 2.0, 1.0]),
    )
    assert matches.mean_distance == 2.0
    assert matches.filtered_by_distance(2.0).query_indices.tolist() == [1, 2, 3]
    # Queries 1 and 3 tie for gallery 8; the lower row wins.
    assert matches.unique_by_gallery().query_indices.tolist() == [1, 2]
    assert MatchArray.empty().unique_by_query().is_empty
    with pytest.raises(ValueError, match="count must not be negative"):
        matches.top_by_distance(-1)


@pytest.mark.parametrize("method", list(SearchMethod), ids=lambda method: method.value)
@pytest.mark.parametrize("kind", [DescriptorKind.FLOAT, DescriptorKind.BINARY])
def test_every_search_finds_the_copies_of_the_query(
    method: SearchMethod, kind: DescriptorKind
) -> None:
    rng = np.random.default_rng(3)
    binary = rng.integers(0, 256, (80, BINARY_DIMENSION), dtype=np.uint8)
    gallery = binary if kind is DescriptorKind.BINARY else binary.astype(np.float32)
    rows = rng.permutation(80)[:30]
    searcher = SearchMethodConfig(method).build_searcher(kind.distance_metric)
    found = searcher.search(gallery[rows], gallery, 1)
    assert found.query_indices.tolist() == list(range(30))
    assert found.gallery_indices[:, 0].tolist() == rows.tolist()
    assert np.allclose(found.distances, 0.0)
    assert searcher.search(gallery[:0], gallery, 3).gallery_indices.shape == (0, 3)
    with pytest.raises(ValueError, match="neighbor_count must be at least 1"):
        searcher.search(gallery, gallery, 0)


@pytest.mark.parametrize(
    "method",
    [method for method in SearchMethod if method.is_exact],
    ids=lambda method: method.value,
)
def test_exact_searches_report_the_same_hamming_distances(
    method: SearchMethod, binary_descriptors: tuple[np.ndarray, np.ndarray]
) -> None:
    query, gallery = binary_descriptors
    searcher = SearchMethodConfig(method).build_searcher(DistanceMetric.HAMMING)
    found = searcher.search(query, gallery, 1)
    nearest = [
        min(int.from_bytes((row ^ other).tobytes()).bit_count() for other in gallery)
        for row in query
    ]
    assert found.distances[:, 0].tolist() == nearest


def test_only_flann_is_approximate() -> None:
    assert [method for method in SearchMethod if not method.is_exact] == [SearchMethod.FLANN]


def test_maximum_distance_is_inclusive_and_positive() -> None:
    query = np.zeros((1, 4), dtype=np.float32)
    gallery = np.array([[3.0, 4.0, 0.0, 0.0]], dtype=np.float32)
    for max_distance, count in ((5.0, 1), (4.9, 0)):
        parameters = MatchingParameters(
            descriptor_kind=DescriptorKind.FLOAT,
            is_ratio_test_enabled=False,
            max_distance=max_distance,
        )
        assert len(KeypointMatcher(parameters).match_descriptors(query, gallery)) == count
    with pytest.raises(ValueError, match="max_distance must be positive"):
        MatchingParameters(descriptor_kind=DescriptorKind.FLOAT, max_distance=0.0)
    with pytest.raises(ValueError, match="neighbor_count must be at least 1"):
        MatchingParameters(
            descriptor_kind=DescriptorKind.FLOAT, neighbor_count=0, is_ratio_test_enabled=False
        )


def test_search_neighbors_returns_the_configured_count(
    float_descriptors: tuple[np.ndarray, np.ndarray],
) -> None:
    parameters = MatchingParameters(descriptor_kind=DescriptorKind.FLOAT, neighbor_count=5)
    found = KeypointMatcher(parameters).search_neighbors(*float_descriptors)
    assert found.gallery_indices.shape == (60, 5)


def make_detections(
    coordinates: list[list[float]], descriptors: np.ndarray | None
) -> DetectionResult:
    keypoints = KeypointArray.from_coordinates(np.array(coordinates))
    return DetectionResult(DetectionMethod.SIFT, keypoints, descriptors)


def test_matched_detections_measure_the_motion_from_query_to_gallery() -> None:
    descriptors = np.arange(6, dtype=np.float32).reshape(3, 2)
    query = make_detections([[0.0, 0.0], [10.0, 10.0], [20.0, 20.0]], descriptors)
    gallery = make_detections([[3.0, 4.0], [10.0, 4.0], [20.0, 35.0]], 10 * descriptors)
    matches = MatchArray(np.array([2, 0, 1]), np.array([2, 0, 1]), np.array([0, 0, 0]))
    matched = MatchedDetections(query, gallery, matches)
    assert matched.displacements.tolist() == [[0.0, 15.0], [3.0, 4.0], [0.0, -6.0]]
    assert matched.displacement_magnitudes.tolist() == [15.0, 5.0, 6.0]
    assert np.allclose(matched.mean_displacement, [1.0, 13.0 / 3.0])
    assert matched.median_displacement.tolist() == [0.0, 4.0]
    assert matched.query_keypoints.x.tolist() == [20.0, 0.0, 10.0]
    assert matched.gallery_keypoints.y.tolist() == [35.0, 4.0, 4.0]
    assert matched.query_descriptors.tolist() == descriptors[[2, 0, 1]].tolist()
    assert matched.gallery_descriptors.tolist() == (10 * descriptors[[2, 0, 1]]).tolist()
    nothing = matched.select(np.zeros(3, dtype=np.bool_))
    assert bool(np.all(np.isnan(nothing.mean_displacement)))
    assert bool(np.all(np.isnan(nothing.median_displacement)))


def test_matched_detections_sort_by_distance() -> None:
    side = make_detections([[0.0, 0.0], [1.0, 1.0]], None)
    matches = MatchArray(np.array([0, 1]), np.array([1, 0]), np.array([2.0, 1.0]))
    matched = MatchedDetections(side, side, matches).sorted_by_distance()
    assert matched.matches.query_indices.tolist() == [1, 0]
    with pytest.raises(ValueError, match="query detection result carries no descriptors"):
        _ = matched.query_descriptors
    with pytest.raises(ValueError, match="gallery detection result carries no descriptors"):
        _ = matched.gallery_descriptors


def test_matcher_rejects_descriptors_of_different_widths() -> None:
    matcher = KeypointMatcher(MatchingParameters(descriptor_kind=DescriptorKind.FLOAT))
    query, gallery = (
        make_detections([[0.0, 0.0]], np.zeros((1, width), dtype=np.float32)) for width in (64, 128)
    )
    with pytest.raises(ValueError, match="same width"):
        matcher.match(query, gallery)


@pytest.fixture(scope="module")
def correspondences() -> tuple[np.ndarray, np.ndarray]:
    """
    Points of a plane seen by a second view 30 pixels to the right, a fifth of them wrong.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        Query and gallery coordinates; every fifth row is an outlier.
    """
    rng = np.random.default_rng(11)
    query = rng.uniform(0.0, 500.0, (100, 2))
    gallery = query + np.array([30.0, 0.0])
    gallery[::5] += rng.uniform(80.0, 200.0, (20, 2))
    return query.astype(np.float32), gallery.astype(np.float32)


@pytest.mark.parametrize("estimator", list(RobustEstimator), ids=lambda e: e.value)
def test_every_estimator_finds_the_homography(
    estimator: RobustEstimator, correspondences: tuple[np.ndarray, np.ndarray]
) -> None:
    fitter = GeometricModelFitter(model=GeometricModel.HOMOGRAPHY, estimator=estimator)
    estimation = fitter.estimate(*correspondences)
    is_expected = np.arange(100) % 5 != 0
    assert np.array_equal(estimation.is_inlier, is_expected)
    assert (estimation.inlier_count, estimation.inlier_ratio) == (80, 0.8)
    expected = np.array([[1.0, 0.0, 30.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    assert np.allclose(estimation.matrix, expected, atol=1e-2)


@pytest.mark.parametrize("estimator", list(RobustEstimator), ids=lambda e: e.value)
def test_every_estimator_finds_a_fundamental_matrix(estimator: RobustEstimator) -> None:
    # Two cameras side by side see a point at depth z shifted along its row by f b / z.
    rng = np.random.default_rng(13)
    query = rng.uniform(0.0, 500.0, (120, 2)).astype(np.float32)
    gallery = query.copy()
    gallery[:, 0] -= rng.uniform(20.0, 90.0, 120).astype(np.float32)
    gallery[::6, 1] += 60.0
    fitter = GeometricModelFitter(model=GeometricModel.FUNDAMENTAL, estimator=estimator)
    estimation = fitter.estimate(query, gallery)
    is_on_row = np.arange(120) % 6 != 0
    assert np.count_nonzero(estimation.is_inlier & is_on_row) >= 95
    assert np.count_nonzero(estimation.is_inlier & ~is_on_row) <= 2
    sides = [np.column_stack([side, np.ones(120)])[is_on_row] for side in (query, gallery)]
    lines = sides[0] @ estimation.matrix.T
    distances = np.abs(np.sum(sides[1] * lines, axis=1)) / np.hypot(lines[:, 0], lines[:, 1])
    assert float(np.median(distances)) < 0.5


def test_geometry_input_is_validated(correspondences: tuple[np.ndarray, np.ndarray]) -> None:
    query, gallery = correspondences
    fitter = GeometricModelFitter()
    with pytest.raises(ValueError, match="gallery_coordinates must have shape"):
        fitter.estimate(query, np.zeros((100, 3), dtype=np.float32))
    with pytest.raises(ValueError, match="same length"):
        fitter.estimate(query, gallery[:-1])
    with pytest.raises(ValueError, match="at least 7 correspondences"):
        fitter.estimate(query[:6], gallery[:6])
    with pytest.raises(ValueError, match="matrix must be 2-D"):
        GeometricEstimation(GeometricModel.HOMOGRAPHY, np.zeros(9), np.ones(4, dtype=np.bool_))


def test_points_without_a_homography_raise() -> None:
    line = np.repeat(np.arange(10, dtype=np.float32), 2).reshape(-1, 2)
    fitter = GeometricModelFitter(model=GeometricModel.HOMOGRAPHY)
    with pytest.raises(RuntimeError, match="no consistent homography"):
        fitter.estimate(line, line)


def test_the_inlier_ratio_of_nothing_is_not_a_number() -> None:
    estimation = GeometricEstimation(
        GeometricModel.HOMOGRAPHY, np.eye(3), np.empty(0, dtype=np.bool_)
    )
    assert np.isnan(estimation.inlier_ratio)
