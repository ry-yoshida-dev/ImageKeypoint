# sparse

## Overview

Keypoint tracking between two frames by pyramidal Lucas-Kanade or RLOF, selected by
`SparseFlowAlgorithm`. The result keeps one row per input keypoint, tracked or not, so it
stays aligned with whatever produced the keypoints.

## Components

| Component | Description |
| --------- | ----------- |
| [`processor.py`](./processor.py) | `SparseFlowProcessor`, the tracking processor |
| [`parameter.py`](./parameter.py) | `SparseFlowParameters`, the tracker settings and the detector that seeds it |
| [`result.py`](./result.py) | `SparseFlowResult`, the tracking outcome as columns |
| [`algorithm.py`](./algorithm.py) | `SparseFlowAlgorithm`, Lucas-Kanade or RLOF |
| [`tracker_output.py`](./tracker_output.py) | `TrackerOutput`, an OpenCV tracker's three outputs, named |

## Examples

```python
from image_keypoint import (
    DetectionMethod,
    DetectionMethodConfig,
    SparseFlowProcessor,
    SparseFlowAlgorithm,
    SparseFlowParameters,
)

tracker = SparseFlowProcessor(
    parameters=SparseFlowParameters(
        algorithm=SparseFlowAlgorithm.RLOF,
        detection=DetectionMethodConfig(DetectionMethod.SHI_TOMASI, {"max_keypoints": 500}),
    )
)
result = tracker.run(first, second)  # or source_coordinates=previous_positions
usable = result.filtered_by_error(20.0).filtered_by_bounds(height, width).tracked()
usable.median_displacement  # (2,)
```
