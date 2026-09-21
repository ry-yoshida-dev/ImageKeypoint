# image_keypoint

## Overview

The package root holds what the package is named after and nothing else: `KeypointArray`,
the single-record `Keypoint`, the array aliases every signature is written in,
`TopSelection`, the ranked cap that both the keypoint and the match columns apply, and
`ReadOnlyArray`, which is what makes "immutable" true of the contents and not just the
fields. None of the five knows about an algorithm.

`descriptor` holds what detection produces and matching consumes. `DistanceMetric` sits
there rather than under `matching` because `DescriptorKind` derives one from the other,
and the reverse arrangement would point a root-level type at a stage above it.

`image_processing` holds the OpenCV image boundary: resizing, channel conversion, shape
validation and dtype normalisation. It is a separate subpackage because it names a
subject rather than a rank, so keypoint code has no reason to drift into it.

`detection`, `matching` and `flow` depend on the root modules and on `image_processing`,
and on nothing else among themselves, except that `matching` and `flow` consume a
`DetectionResult`.

```text
keypoint ─────────┬── detection ──┬── matching
descriptor ───────┤               └── flow
image_processing ─┴── visualization
```

This is why there is one package rather than three. In OpenCVKeypoint the matching
package imported the detection package to reach a result type, and the shared keypoint
container had no home; here `KeypointArray` is the package root and both sides depend
on it.

## Components

| Component | Description |
| --------- | ----------- |
| [`keypoint_array.py`](./keypoint_array.py) | `KeypointArray`, a batch of keypoints held as parallel columns |
| [`keypoint.py`](./keypoint.py) | `Keypoint`, one record, returned by integer indexing |
| [`top_selection.py`](./top_selection.py) | `TopSelection`, the `count` smallest values of a column without sorting the rest |
| [`read_only_array.py`](./read_only_array.py) | `ReadOnlyArray`, the read-only view every value type stores its columns as |
| [`type_alias.py`](./type_alias.py) | Precisely typed array aliases used throughout the package |
| [`descriptor/`](./descriptor/README.md) | `DescriptorKind` and the `DistanceMetric` it implies |
| [`image_processing/`](./image_processing/README.md) | Resize, channel conversion, validation and dtype normalisation at the OpenCV boundary |
| [`detection/`](./detection/README.md) | Detectors, their parameters and `DetectionResult` |
| [`matching/`](./matching/README.md) | Nearest-descriptor search, match filtering and geometric verification |
| [`flow/`](./flow/README.md) | Dense and sparse optical flow |
| [`visualization/`](./visualization/README.md) | Drawing helpers for keypoints, matches and flow |

Every public name is re-exported from the package root, so `from image_keypoint import
KeypointMatcher` is the intended import style; the subpackages are documented for
readers, not as separate import paths.

## Examples

### The data layout

```python
from image_keypoint import SiftParameters

result = SiftParameters().build_detector().detect(image)

result.keypoints.coordinates  # (N, 2) float32
result.keypoints.x  # (N,)   float32 view
result.keypoints.responses  # (N,)   float32
result.descriptors  # (N, 128) float32
result.keypoints[0]  # a single Keypoint record
```

Columns a detector cannot measure hold `nan`, and the array says so:

```python
corners = ShiTomasiParameters().build_detector().detect(image)
corners.keypoints.is_angle_available  # False
corners.keypoints.is_size_available  # False
corners.keypoints.is_response_available  # True, so the corners can be ranked
```

### Composing transformations

Results are immutable, so transformations chain and nothing is mutated in place:

```python
strongest_in_region = result.filtered_by_mask(region_mask).top_by_response(500)
```

Descriptor rows follow the keypoints through every one of those steps.

The columns are stored as read-only views, so the immutability covers the contents and
not only the fields:

```python
result.keypoints.coordinates[0, 0] = 0.0  # ValueError: assignment destination is read-only
```

No data is copied to achieve that. What it cannot cover is an array the caller kept a
reference to: `KeypointArray.from_coordinates(points)` does not copy `points` when its
dtype and layout already fit, so writing through `points` afterwards still reaches the
array. Hand a value type an array and treat it as given away, or pass a copy.
