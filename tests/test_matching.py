from __future__ import annotations

import cv2
import numpy as np
import pytest

from image_keypoint import (
    BruteForceKnnSearch,
    DescriptorKind,
    DetectionMethod,
    DetectionParameters,
    DistanceCalculator,
    DistanceMetric,
    GeometricModel,
    ImageArray,
    KeypointMatcher,
    KnnMatchArray,
    MatchArray,
    MatchBackend,
    MatchingParameters,
    NumpyKnnSearch,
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
            [sum((int(a) ^ int(b)).bit_count() for a, b in zip(row, column)) for column in gallery]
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
    opencv_result = BruteForceKnnSearch(metric=DistanceMetric.L2).search(query, gallery, 2)
    numpy_result = NumpyKnnSearch(metric=DistanceMetric.L2, block_size=16).search(query, gallery, 2)
    assert np.array_equal(opencv_result.gallery_indices, numpy_result.gallery_indices)
    assert np.allclose(opencv_result.distances, numpy_result.distances, rtol=1e-4)


def test_neighbors_are_ordered_by_distance(
    float_descriptors: tuple[np.ndarray, np.ndarray],
) -> None:
    query, gallery = float_descriptors
    neighbors = NumpyKnnSearch(metric=DistanceMetric.L2).search(query, gallery, 4)
    assert bool(np.all(np.diff(neighbors.distances, axis=1) >= 0.0))


def test_block_size_does_not_change_the_result(
    float_descriptors: tuple[np.ndarray, np.ndarray],
) -> None:
    query, gallery = float_descriptors
    single = NumpyKnnSearch(metric=DistanceMetric.L2, block_size=1).search(query, gallery, 2)
    whole = NumpyKnnSearch(metric=DistanceMetric.L2, block_size=1024).search(query, gallery, 2)
    assert np.array_equal(single.gallery_indices, whole.gallery_indices)


def test_empty_query_yields_an_empty_result(
    float_descriptors: tuple[np.ndarray, np.ndarray],
) -> None:
    _, gallery = float_descriptors
    result = NumpyKnnSearch(metric=DistanceMetric.L2).search(
        np.empty((0, SIFT_DIMENSION), dtype=np.float32), gallery, 2
    )
    assert len(result) == 0
    assert result.neighbor_count == 2


def test_gallery_smaller_than_k_yields_an_empty_result(
    float_descriptors: tuple[np.ndarray, np.ndarray],
) -> None:
    query, gallery = float_descriptors
    result = NumpyKnnSearch(metric=DistanceMetric.L2).search(query, gallery[:1], 2)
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


def test_mutual_best_keeps_only_agreed_matches() -> None:
    matches = MatchArray(
        query_indices=np.array([0, 0, 1, 2]),
        gallery_indices=np.array([5, 6, 5, 7]),
        distances=np.array([1.0, 0.5, 2.0, 3.0]),
    )
    mutual = matches.mutual_best()
    assert list(zip(mutual.query_indices.tolist(), mutual.gallery_indices.tolist())) == [
        (0, 6),
        (2, 7),
    ]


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
    result = DetectionParameters(method=DetectionMethod.ORB).build_detector().detect(textured_image)
    matcher = KeypointMatcher(parameters=MatchingParameters(descriptor_kind=DescriptorKind.FLOAT))
    with pytest.raises(ValueError, match="binary descriptors"):
        matcher.match(result, result)


def test_matcher_rejects_a_detector_without_descriptors(
    textured_image: ImageArray,
) -> None:
    result = (
        DetectionParameters(method=DetectionMethod.FAST).build_detector().detect(textured_image)
    )
    matcher = KeypointMatcher(parameters=MatchingParameters(descriptor_kind=DescriptorKind.BINARY))
    with pytest.raises(ValueError, match="carries no descriptors"):
        matcher.match(result, result)


@pytest.mark.parametrize("backend", list(MatchBackend), ids=lambda b: b.value)
def test_matching_recovers_the_true_homography(
    backend: MatchBackend,
    textured_image: ImageArray,
    warped_image: ImageArray,
    true_homography: np.ndarray,
) -> None:
    detector = DetectionParameters(
        method=DetectionMethod.SIFT,
        max_keypoints=600,
    ).build_detector()
    matcher = KeypointMatcher(
        parameters=MatchingParameters(
            descriptor_kind=DescriptorKind.FLOAT,
            backend=backend,
        )
    )
    pair = matcher.match(detector.detect(textured_image), detector.detect(warped_image))
    inliers = pair.filter_outliers(model=GeometricModel.HOMOGRAPHY)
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
    detector = DetectionParameters(
        method=DetectionMethod.SIFT,
        max_keypoints=600,
    ).build_detector()
    matcher = KeypointMatcher(parameters=MatchingParameters(descriptor_kind=DescriptorKind.FLOAT))
    pair = matcher.match(detector.detect(textured_image), detector.detect(warped_image))
    estimation = pair.estimate_geometry(model=GeometricModel.HOMOGRAPHY)
    assert estimation.inlier_ratio > 0.5
    normalized = estimation.matrix / estimation.matrix[2, 2]
    expected = true_homography / true_homography[2, 2]
    assert np.allclose(normalized, expected, atol=0.5)


def test_outlier_filtering_needs_enough_matches(
    textured_image: ImageArray,
) -> None:
    detector = DetectionParameters(
        method=DetectionMethod.SIFT,
        max_keypoints=600,
    ).build_detector()
    matcher = KeypointMatcher(parameters=MatchingParameters(descriptor_kind=DescriptorKind.FLOAT))
    pair = matcher.match(detector.detect(textured_image), detector.detect(textured_image))
    with pytest.raises(ValueError, match="at least 4 correspondences"):
        pair.top_by_distance(3).filter_outliers(model=GeometricModel.HOMOGRAPHY)


def test_matched_pair_rejects_out_of_range_indices(
    textured_image: ImageArray,
) -> None:
    from image_keypoint import MatchedPair

    result = (
        DetectionParameters(method=DetectionMethod.SIFT).build_detector().detect(textured_image)
    )
    with pytest.raises(ValueError, match="match indices must lie"):
        MatchedPair(
            query=result,
            gallery=result,
            matches=MatchArray(
                query_indices=np.array([len(result)]),
                gallery_indices=np.array([0]),
                distances=np.array([1.0]),
            ),
        )


def test_matched_pair_coordinates_are_gathered_by_index(
    textured_image: ImageArray,
    warped_image: ImageArray,
) -> None:
    detector = DetectionParameters(
        method=DetectionMethod.SIFT,
        max_keypoints=200,
    ).build_detector()
    query, gallery = detector.detect(textured_image), detector.detect(warped_image)
    matcher = KeypointMatcher(parameters=MatchingParameters(descriptor_kind=DescriptorKind.FLOAT))
    pair = matcher.match(query, gallery)
    assert pair.query_coordinates.shape == (len(pair), 2)
    assert np.array_equal(
        pair.query_coordinates,
        query.keypoints.coordinates[pair.matches.query_indices],
    )
    assert pair.displacements.shape == (len(pair), 2)


def test_empty_descriptors_produce_no_matches() -> None:
    matcher = KeypointMatcher(parameters=MatchingParameters(descriptor_kind=DescriptorKind.FLOAT))
    matches = matcher.match_descriptors(
        np.empty((0, SIFT_DIMENSION), dtype=np.float32),
        np.empty((0, SIFT_DIMENSION), dtype=np.float32),
    )
    assert matches.is_empty
    assert np.isnan(matches.mean_distance)
