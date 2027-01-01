from __future__ import annotations

from dataclasses import FrozenInstanceError
from importlib.util import find_spec

import numpy as np
import pytest
from image_tools import FixedScaleResizer, Interpolation

from image_keypoint import (
    AgastParameters,
    AgastType,
    AkazeDescriptorType,
    AkazeParameters,
    DescriptorKind,
    DetectionMethod,
    DetectionMethodConfig,
    DetectionParameters,
    DetectionResult,
    Diffusivity,
    DistanceMetric,
    FastParameters,
    FastType,
    HarrisParameters,
    ImageArray,
    KazeParameters,
    KeypointArray,
    KeypointMatcher,
    MatchingParameters,
    OrbParameters,
    OrbScoreType,
    ShiTomasiParameters,
    SiftDescriptorNormalization,
    SiftParameters,
    SimpleBlobParameters,
)

FEATURE2D_METHODS = [method for method in DetectionMethod if method.is_feature2d_backed]
INSTALLED_METHODS = [
    method
    for method in DetectionMethod
    if not method.is_learned or find_spec("inference_engine") is not None
]


def build(method: DetectionMethod) -> DetectionParameters:
    """
    Default parameters for a method, taken from the method itself.

    Parameters
    ----------
    method : DetectionMethod
        Method to configure.

    Returns
    -------
    DetectionParameters
        Freshly constructed parameters of the method's own class.
    """
    return method.parameter_class()


@pytest.mark.parametrize("method", INSTALLED_METHODS, ids=lambda m: m.value)
def test_every_method_has_its_own_parameter_class(method: DetectionMethod) -> None:
    parameters = build(method)
    assert isinstance(parameters, DetectionParameters)
    assert parameters.method is method


@pytest.mark.parametrize("method", FEATURE2D_METHODS, ids=lambda m: m.value)
def test_every_feature2d_method_runs(
    method: DetectionMethod,
    textured_image: ImageArray,
) -> None:
    result = build(method).build_detector().detect(textured_image)
    assert isinstance(result, DetectionResult)
    assert result.method is method
    assert len(result) == result.keypoints.count


@pytest.mark.parametrize("method", FEATURE2D_METHODS, ids=lambda m: m.value)
def test_descriptor_kind_matches_the_method(
    method: DetectionMethod,
    textured_image: ImageArray,
) -> None:
    result = build(method).build_detector().detect(textured_image)
    if result.is_empty:
        pytest.skip(f"{method.value} found no keypoints in the fixture image")
    assert result.descriptor_kind is method.descriptor_kind


@pytest.mark.parametrize("method", FEATURE2D_METHODS, ids=lambda m: m.value)
def test_descriptors_align_with_keypoints(
    method: DetectionMethod,
    textured_image: ImageArray,
) -> None:
    result = build(method).build_detector().detect(textured_image)
    if result.descriptors is None:
        pytest.skip(f"{method.value} produces no descriptors")
    assert result.descriptors.shape[0] == len(result)


def test_orb_feature_count_reaches_the_backend(textured_image: ImageArray) -> None:
    few = OrbParameters(feature_count=50).build_detector().detect(textured_image)
    many = OrbParameters(feature_count=1500).build_detector().detect(textured_image)
    assert len(few) <= 50
    assert len(many) > 50


def test_fast_threshold_reaches_the_backend(textured_image: ImageArray) -> None:
    strict = FastParameters(threshold=60).build_detector().detect(textured_image)
    loose = FastParameters(threshold=5).build_detector().detect(textured_image)
    assert len(strict) < len(loose)


def test_sift_contrast_threshold_reaches_the_backend(textured_image: ImageArray) -> None:
    strict = SiftParameters(contrast_threshold=0.2).build_detector().detect(textured_image)
    loose = SiftParameters(contrast_threshold=0.01).build_detector().detect(textured_image)
    assert len(strict) < len(loose)


def test_root_sift_is_the_square_root_of_the_l1_normalized_descriptors(
    textured_image: ImageArray,
) -> None:
    plain = SiftParameters().build_detector().detect(textured_image)
    root = (
        SiftParameters(descriptor_normalization=SiftDescriptorNormalization.ROOT)
        .build_detector()
        .detect(textured_image)
    )
    assert plain.descriptors is not None
    assert root.descriptors is not None
    assert len(plain) > 0
    np.testing.assert_array_equal(root.keypoints.coordinates, plain.keypoints.coordinates)
    histograms = plain.descriptors.astype(np.float64)
    expected = np.sqrt(histograms / histograms.sum(axis=1, keepdims=True))
    assert root.descriptors.dtype == np.float32
    np.testing.assert_allclose(root.descriptors, expected, rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(np.linalg.norm(root.descriptors, axis=1), 1.0, rtol=1e-5)


def test_root_sift_keeps_a_descriptor_of_zeros() -> None:
    descriptors = np.zeros((2, 128), dtype=np.float32)
    descriptors[1, :4] = [1.0, 1.0, 2.0, 0.0]
    root = SiftDescriptorNormalization.ROOT.apply(descriptors)
    np.testing.assert_array_equal(root[0], 0.0)
    np.testing.assert_allclose(root[1, :4], np.sqrt([0.25, 0.25, 0.5, 0.0]))


def test_l2_sift_normalization_keeps_the_descriptors() -> None:
    descriptors = np.arange(256, dtype=np.float32).reshape(2, 128)
    assert SiftDescriptorNormalization.L2.apply(descriptors) is descriptors


def test_simple_blob_area_filter_reaches_the_backend(textured_image: ImageArray) -> None:
    wide = SimpleBlobParameters(min_area=1.0, max_area=100000.0)
    narrow = SimpleBlobParameters(min_area=1.0, max_area=30.0)
    assert len(narrow.build_detector().detect(textured_image)) < len(
        wide.build_detector().detect(textured_image)
    )


def test_mask_restricts_keypoints_to_the_allowed_region(
    textured_image: ImageArray,
    left_half_mask: np.ndarray,
) -> None:
    masked = SiftParameters().build_detector().detect(textured_image, left_half_mask)
    assert len(masked) > 0
    assert bool(np.all(masked.keypoints.x < textured_image.shape[1] / 2))


def test_mask_is_honoured_by_methods_that_ignore_it(
    textured_image: ImageArray,
    left_half_mask: np.ndarray,
) -> None:
    masked = SimpleBlobParameters().build_detector().detect(textured_image, left_half_mask)
    assert bool(np.all(masked.keypoints.x < textured_image.shape[1] / 2))


def test_mask_and_cap_apply_together(
    textured_image: ImageArray,
    left_half_mask: np.ndarray,
) -> None:
    detector = SiftParameters(max_keypoints=15).build_detector()
    result = detector.detect(textured_image, left_half_mask)
    assert len(result) == 15
    assert bool(np.all(result.keypoints.x < textured_image.shape[1] / 2))


def test_cap_never_reaches_past_the_mask(
    textured_image: ImageArray,
    left_half_mask: np.ndarray,
) -> None:
    unmasked = len(SiftParameters().build_detector().detect(textured_image))
    detector = SiftParameters(max_keypoints=unmasked).build_detector()
    result = detector.detect(textured_image, left_half_mask)
    assert len(result) < unmasked
    assert bool(np.all(result.keypoints.x < textured_image.shape[1] / 2))


def test_mask_shape_must_match_the_image(textured_image: ImageArray) -> None:
    detector = SiftParameters().build_detector()
    with pytest.raises(ValueError, match="mask shape must match the image"):
        detector.detect(textured_image, np.ones((7, 7), dtype=np.uint8))


def test_scaling_maps_coordinates_back_to_the_input_image(
    textured_image: ImageArray,
) -> None:
    height, width = textured_image.shape[:2]
    result = SiftParameters(scale_factor=0.5).build_detector().detect(textured_image)
    assert len(result) > 0
    assert bool(np.all(result.keypoints.inside_bounds(height, width)))


def test_max_keypoints_caps_the_result(textured_image: ImageArray) -> None:
    assert len(SiftParameters(max_keypoints=25).build_detector().detect(textured_image)) == 25


def test_max_keypoints_keeps_the_strongest_in_order(textured_image: ImageArray) -> None:
    full = SiftParameters().build_detector().detect(textured_image)
    capped = SiftParameters(max_keypoints=20).build_detector().detect(textured_image)
    responses = capped.keypoints.responses
    assert bool(np.all(responses[:-1] >= responses[1:]))
    assert float(responses.min()) >= float(np.sort(full.keypoints.responses)[-20])


def test_brief_adds_binary_descriptors(textured_image: ImageArray) -> None:
    result = FastParameters(is_brief_applied=True).build_detector().detect(textured_image)
    assert result.descriptor_kind is DescriptorKind.BINARY
    assert result.descriptors is not None


def test_brief_descriptor_length_reaches_the_backend(textured_image: ImageArray) -> None:
    result = (
        AgastParameters(is_brief_applied=True, brief_descriptor_bytes=64)
        .build_detector()
        .detect(textured_image)
    )
    assert result.descriptors is not None
    assert result.descriptor_dimension == 64


def test_brief_replaces_the_descriptors_of_a_binary_method(textured_image: ImageArray) -> None:
    plain = OrbParameters().build_detector().detect(textured_image)
    brief = (
        OrbParameters(is_brief_applied=True, brief_descriptor_bytes=64)
        .build_detector()
        .detect(textured_image)
    )
    assert plain.descriptor_dimension == 32
    assert brief.descriptor_kind is DescriptorKind.BINARY
    assert brief.descriptor_dimension == 64


def test_brief_is_rejected_for_methods_that_cannot_take_it() -> None:
    with pytest.raises(ValueError, match="BRIEF descriptors are not available"):
        SiftParameters(is_brief_applied=True)


def test_harris_reports_a_response_per_corner(textured_image: ImageArray) -> None:
    result = HarrisParameters(response_threshold=0.05).build_detector().detect(textured_image)
    assert len(result) > 0
    assert result.keypoints.is_response_available


def test_shi_tomasi_reports_a_response_per_corner(textured_image: ImageArray) -> None:
    result = ShiTomasiParameters(response_threshold=0.05).build_detector().detect(textured_image)
    assert len(result) > 0
    assert result.keypoints.is_response_available
    assert bool(np.all(~np.isnan(result.keypoints.responses)))


@pytest.mark.parametrize("parameter_class", [HarrisParameters, ShiTomasiParameters])
def test_corner_suppression_reduces_the_corner_count(
    parameter_class: type[HarrisParameters | ShiTomasiParameters],
    textured_image: ImageArray,
) -> None:
    suppressed = parameter_class(response_threshold=0.05).build_detector().detect(textured_image)
    raw = (
        parameter_class(response_threshold=0.05, is_non_max_suppressed=False)
        .build_detector()
        .detect(textured_image)
    )
    assert len(suppressed) < len(raw)


def test_shi_tomasi_honours_its_keypoint_cap(textured_image: ImageArray) -> None:
    result = ShiTomasiParameters(max_keypoints=40).build_detector().detect(textured_image)
    assert len(result) <= 40


def test_a_method_registers_one_parameter_class() -> None:
    with pytest.raises(TypeError, match="Harris already has parameters"):
        _ = type("SecondHarrisParameters", (HarrisParameters,), {}, method=DetectionMethod.HARRIS)


def test_parameters_reject_values_of_the_wrong_type() -> None:
    with pytest.raises(TypeError, match="feature_count must be an integer"):
        OrbParameters(feature_count=1.5)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]
    with pytest.raises(TypeError, match="is_brief_applied must be a boolean"):
        FastParameters(is_brief_applied=1)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]
    with pytest.raises(ValueError, match="contrast_threshold must be finite"):
        SiftParameters(contrast_threshold=float("nan"))


def test_negative_scale_factor_is_rejected() -> None:
    with pytest.raises(ValueError, match="scale_factor must be positive"):
        SiftParameters(scale_factor=0.0)


def test_result_filtering_keeps_descriptors_aligned(textured_image: ImageArray) -> None:
    result = SiftParameters().build_detector().detect(textured_image)
    kept = result.top_by_response(10)
    assert kept.descriptors is not None
    assert kept.descriptors.shape[0] == len(kept) == 10


def test_empty_result_is_consistent() -> None:
    result = DetectionResult.empty(DetectionMethod.SIFT)
    assert result.is_empty
    assert result.descriptor_kind is DescriptorKind.NONE
    assert result.descriptor_dimension == 0


def test_parameters_reject_mutation() -> None:
    parameters = SiftParameters(scale_factor=0.5)
    with pytest.raises(FrozenInstanceError):
        parameters.scale_factor = 0.25  # type: ignore[misc]


def test_image_resizer_follows_the_settings_it_is_derived_from() -> None:
    parameters = SiftParameters(scale_factor=0.5, interpolation=Interpolation.AREA)
    assert parameters.image_resizer == FixedScaleResizer(
        scale=0.5, interpolation=Interpolation.AREA
    )


def test_equal_configurations_compare_equal_and_hash() -> None:
    assert SiftParameters(scale_factor=0.5) == SiftParameters(scale_factor=0.5)
    assert len({SiftParameters(), SiftParameters()}) == 1


def test_the_cap_orders_by_response_whether_or_not_it_binds(
    textured_image: ImageArray,
) -> None:
    detected = len(SiftParameters().build_detector().detect(textured_image))
    for cap in (detected + 10, detected, detected - 1):
        responses = (
            SiftParameters(max_keypoints=cap)
            .build_detector()
            .detect(textured_image)
            .keypoints.responses
        )
        assert bool(np.all(responses[:-1] >= responses[1:])), cap


def test_detections_are_read_only(textured_image: ImageArray) -> None:
    result = SiftParameters(max_keypoints=10).build_detector().detect(textured_image)
    with pytest.raises(ValueError, match="read-only"):
        result.keypoints.coordinates[0, 0] = 0.0
    assert result.descriptors is not None
    with pytest.raises(ValueError, match="read-only"):
        result.descriptors[0, 0] = 0


def test_a_result_carries_the_shape_of_its_image(textured_image: ImageArray) -> None:
    result = OrbParameters(scale_factor=0.5).build_detector().detect(textured_image)
    assert result.image_shape == textured_image.shape
    assert result.top_by_response(3).image_shape == textured_image.shape
    height, width = textured_image.shape
    assert result.scaled(2.0).image_shape == (2 * height, 2 * width)
    with pytest.raises(ValueError, match="image_shape"):
        _ = DetectionResult(result.method, result.keypoints, result.descriptors, (0, 10))


@pytest.mark.parametrize("descriptor_type", list(AkazeDescriptorType), ids=lambda t: t.value)
def test_akaze_descriptors_are_of_the_kind_their_type_names(
    descriptor_type: AkazeDescriptorType, textured_image: ImageArray
) -> None:
    parameters = AkazeParameters(descriptor_type=descriptor_type)
    result = parameters.build_detector().detect(textured_image)
    assert len(result) > 0
    assert result.descriptor_kind is descriptor_type.descriptor_kind


@pytest.mark.parametrize("descriptor_type", list(AkazeDescriptorType), ids=lambda t: t.value)
def test_only_oriented_akaze_descriptors_match_a_turned_image(
    descriptor_type: AkazeDescriptorType, textured_image: ImageArray
) -> None:
    detector = AkazeParameters(descriptor_type=descriptor_type).build_detector()
    parameters = MatchingParameters(descriptor_kind=descriptor_type.descriptor_kind)
    matched = KeypointMatcher(parameters).match(
        detector.detect(textured_image),
        detector.detect(np.ascontiguousarray(np.rot90(textured_image))),
    )
    # A quarter turn takes the pixel (x, y) to (y, width - 1 - x).
    turned = np.stack(
        [
            matched.query_coordinates[:, 1],
            textured_image.shape[1] - 1 - matched.query_coordinates[:, 0],
        ],
        axis=1,
    )
    is_correct = np.hypot(*(matched.gallery_coordinates - turned).T) < 3.0
    if descriptor_type.is_rotation_invariant:
        assert np.count_nonzero(is_correct) > 50
    else:
        assert np.count_nonzero(is_correct) < 10


@pytest.mark.parametrize("parameter_class", [KazeParameters, AkazeParameters])
def test_every_diffusivity_builds_another_scale_space(
    parameter_class: type[KazeParameters | AkazeParameters], textured_image: ImageArray
) -> None:
    found = {
        parameter_class(diffusivity=diffusivity)
        .build_detector()
        .detect(textured_image)
        .keypoints.responses.tobytes()
        for diffusivity in Diffusivity
    }
    assert len(found) == len(Diffusivity)


def test_orb_ranks_by_the_chosen_score(textured_image: ImageArray) -> None:
    fast, harris = (
        OrbParameters(score_type=score).build_detector().detect(textured_image).keypoints.responses
        for score in (OrbScoreType.FAST, OrbScoreType.HARRIS)
    )
    # A FAST score is a whole number of grey levels; a Harris score is a small fraction.
    assert bool(np.all(fast == np.rint(fast)))
    assert bool(np.all(fast >= OrbParameters().fast_threshold))
    assert bool(np.all(np.abs(harris) < 1.0))


def test_every_segment_test_runs(textured_image: ImageArray) -> None:
    counts = [
        len(parameters.build_detector().detect(textured_image))
        for parameters in (
            *(FastParameters(detector_type=kind) for kind in FastType),
            *(AgastParameters(detector_type=kind) for kind in AgastType),
        )
    ]
    assert min(counts) > 0
    assert len({kind.cv2_flag for kind in FastType}) == len(FastType)
    assert len({kind.cv2_flag for kind in AgastType}) == len(AgastType)


@pytest.mark.parametrize("parameter_class", [HarrisParameters, ShiTomasiParameters])
def test_corners_of_a_square_are_found_where_they_are(
    parameter_class: type[HarrisParameters | ShiTomasiParameters],
) -> None:
    image = np.zeros((60, 80), dtype=np.uint8)
    image[20:40, 30:60] = 255
    result = parameter_class(response_threshold=0.5).build_detector().detect(image)
    corners = np.array([[30, 20], [59, 20], [30, 39], [59, 39]])
    offsets = np.max(np.abs(result.coordinates[:, np.newaxis] - corners), axis=2)
    assert bool(np.all(np.min(offsets, axis=0) <= 1.0))
    assert bool(np.all(np.min(offsets, axis=1) <= 1.0))


@pytest.mark.parametrize("parameter_class", [HarrisParameters, ShiTomasiParameters])
def test_an_image_without_corners_gives_an_empty_result(
    parameter_class: type[HarrisParameters | ShiTomasiParameters],
    textured_image: ImageArray,
) -> None:
    detector = parameter_class().build_detector()
    assert detector.detect(np.full((40, 40), 90, dtype=np.uint8)).is_empty
    assert detector.detect(textured_image, np.zeros_like(textured_image)).is_empty


def test_invariance_is_reported_per_method() -> None:
    invariant = {"SIFT", "KAZE", "AKAZE", "ORB", "BRISK"}
    assert {method.value for method in DetectionMethod if method.is_scale_invariant} == invariant
    assert {method.value for method in DetectionMethod if method.is_rotation_invariant} == invariant


def test_descriptor_kinds_know_their_metric_and_storage() -> None:
    assert DescriptorKind.BINARY.distance_metric is DistanceMetric.HAMMING
    assert DescriptorKind.FLOAT.distance_metric is DistanceMetric.L2
    assert DescriptorKind.BINARY.numpy_dtype == np.uint8
    assert DescriptorKind.FLOAT.numpy_dtype == np.float32
    with pytest.raises(ValueError, match="no metric"):
        _ = DescriptorKind.NONE.distance_metric
    with pytest.raises(ValueError, match="no storage dtype"):
        _ = DescriptorKind.NONE.numpy_dtype


def make_result() -> DetectionResult:
    return DetectionResult(
        method=DetectionMethod.SIFT,
        keypoints=KeypointArray.from_coordinates(
            np.array([[1.0, 1.0], [8.0, 2.0], [3.0, 7.0]]), responses=np.array([1.0, 3.0, 2.0])
        ),
        descriptors=np.arange(6, dtype=np.float32).reshape(3, 2),
    )


def test_filters_keep_keypoints_and_descriptors_together() -> None:
    result = make_result()
    mask = np.zeros((10, 10), dtype=np.uint8)
    mask[:, 5:] = 1
    for kept in (
        result.filtered_by_mask(mask),
        result.filtered(np.array([False, True, False])),
        result.top_by_response(1),
    ):
        assert kept.coordinates.tolist() == [[8.0, 2.0]]
        assert kept.descriptors is not None
        assert kept.descriptors.tolist() == [[2.0, 3.0]]
    assert result.top_by_response(3) is result
    assert result.top_by_response(0).is_empty


def test_misaligned_results_are_rejected() -> None:
    result = make_result()
    with pytest.raises(ValueError, match="is_kept must have shape"):
        result.filtered(np.array([True]))
    with pytest.raises(ValueError, match="count must not be negative"):
        result.top_by_response(-1)
    with pytest.raises(ValueError, match="one row per keypoint"):
        DetectionResult(result.method, result.keypoints, np.zeros((2, 2), dtype=np.float32))
    with pytest.raises(ValueError, match=r"descriptors must have shape \(N, D\)"):
        DetectionResult(result.method, result.keypoints, np.zeros(3, dtype=np.float32))


def test_equal_method_configurations_compare_equal() -> None:
    configuration = DetectionMethodConfig(DetectionMethod.ORB)
    explicit = DetectionMethodConfig(DetectionMethod.ORB, {"feature_count": 500})
    assert configuration == explicit
    assert hash(configuration) == hash(explicit)
    assert configuration != DetectionMethodConfig(DetectionMethod.ORB, {"feature_count": 501})
    assert configuration != DetectionMethodConfig(DetectionMethod.BRISK)
