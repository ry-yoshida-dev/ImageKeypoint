# image_keypoint

## Overview

The package root holds the algorithm-independent value types: `KeypointArray`, the
single-record `Keypoint`, the array aliases, `LowestValueSelector` and `ReadOnlyArray`. Every
public name is re-exported here, so `from image_keypoint import KeypointMatcher` is the
intended import style. The learned methods are imported when they are first used, so the
package itself loads without PyTorch.

## Components

| Component | Description |
| --------- | ----------- |
| [`keypoint_array.py`](./keypoint_array.py) | `KeypointArray`, a batch of keypoints held as parallel columns |
| [`keypoint.py`](./keypoint.py) | `Keypoint`, one record, returned by integer indexing |
| [`lowest_value_selector.py`](./lowest_value_selector.py) | `LowestValueSelector`, the `count` smallest values of a column without sorting the rest |
| [`read_only_array.py`](./read_only_array.py) | `ReadOnlyArray`, the read-only view every value type stores its columns as |
| [`type_alias.py`](./type_alias.py) | Domain-specific aliases (images, masks, descriptors, selectors); dtype aliases come from `array_type` |
| [`descriptor/`](./descriptor/README.md) | `DescriptorKind` and the `DistanceMetric` it implies |
| [`image_processing/`](./image_processing/README.md) | Resize, channel conversion, validation and dtype normalisation at the OpenCV boundary |
| [`detection/`](./detection/README.md) | Detectors, their parameters and `DetectionResult` |
| [`matching/`](./matching/README.md) | Nearest-descriptor search, match filtering and geometric verification |
| [`flow/`](./flow/README.md) | Dense and sparse optical flow |
| [`visualization/`](./visualization/README.md) | Drawing helpers for keypoints, matches and flow |
| [`weights/`](./weights/README.md) | Published weights of the learned detectors and matchers |
| [`learned_extra.py`](./learned_extra.py) | `LearnedExtra`, the optional packages the learned methods need |

## Examples

```python
from image_keypoint import SiftParameters

result = SiftParameters().build_detector().detect(image)

result.keypoints.coordinates  # (N, 2) float32, read-only
result.keypoints.responses  # (N,) float32
result.descriptors  # (N, 128) float32
result.keypoints[0]  # a single Keypoint record

strongest_in_region = result.filtered_by_mask(region_mask).top_by_response(500)
```
