# image_keypoint

## Overview

The package is layered so that the array containers do not depend on the algorithms
that fill them. `core` defines the containers and the conversions shared by everything
else; `detection`, `matching` and `flow` each depend on `core` and on nothing else
among themselves, except that `matching` and `flow` consume a `DetectionResult`.

```text
core ──┬── detection ──┬── matching
       │               └── flow
       └── visualization
```

This is why there is one package rather than three. In OpenCVKeypoint the matching
package imported the detection package to reach a result type, and the shared keypoint
container had no home; here `KeypointArray` lives in `core` and both sides depend on it.

## Components

| Component | Description |
| --------- | ----------- |
| [`core/`](./core/README.md) | Array containers, dtype conversions and the enums shared by every stage |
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
from image_keypoint import DetectionMethod, DetectionParameters

result = DetectionParameters(method=DetectionMethod.SIFT).build_detector().detect(image)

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
```

### Composing transformations

Results are immutable, so transformations chain and nothing is mutated in place:

```python
strongest_in_region = result.filtered_by_mask(region_mask).top_by_response(500)
```

Descriptor rows follow the keypoints through every one of those steps.
