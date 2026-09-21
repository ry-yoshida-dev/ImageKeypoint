# sparse

## Overview

Keypoint tracking between two frames, by pyramidal Lucas-Kanade or by RLOF. The two
trackers differ in which OpenCV function runs and whether the frames are colour, so
they are one processor selected by `SparseFlowAlgorithm` rather than a class hierarchy.

Colour reaches RLOF intact. RLOF models illumination change from colour, so reducing a
frame to grayscale and expanding it back would hand it three identical channels and
defeat the point of choosing it; Lucas-Kanade gets the grayscale it wants instead.

RLOF needs both layouts at once, since the estimate it refines comes from Lucas-Kanade
on the luminance of the same frames. Each layout is derived from the scaled frame rather
than from the other, so a grayscale input is converted once to colour instead of being
expanded and immediately reduced back.

Three things differ from OpenCVKeypoint here. Coordinates use `(N, 2)` throughout, with
OpenCV's `(N, 1, 2)` layout confined to the processor and its `(N, 1)` `uint8` status
replaced by a boolean column. Every input keypoint keeps its row, successes and failures
alike, so the result stays aligned with whatever produced those keypoints. And an empty
result stays empty: the statistics return `nan` instead of the library inventing a
zero-valued keypoint to average over.

## Components

| Component | Description |
| --------- | ----------- |
| [`processor.py`](./processor.py) | `SparseFlow`, the tracking processor |
| [`parameter.py`](./parameter.py) | `SparseFlowParameters` |
| [`result.py`](./result.py) | `SparseFlowResult`, the tracking outcome as columns |
| [`algorithm.py`](./algorithm.py) | `SparseFlowAlgorithm`, Lucas-Kanade or RLOF |
| [`tracker_output.py`](./tracker_output.py) | `TrackerOutput`, an OpenCV tracker's three outputs, named |

## Examples

### Choosing what to track

The detector seeds the keypoints by default, any detector can take its place, and
`source_coordinates` bypasses detection entirely.

```python
from image_keypoint import (
    ShiTomasiParameters,
    SiftParameters,
    SparseFlow,
    SparseFlowAlgorithm,
    SparseFlowParameters,
)

default = SparseFlow(parameters=SparseFlowParameters())  # Shi-Tomasi
corners = SparseFlow(
    parameters=SparseFlowParameters(algorithm=SparseFlowAlgorithm.RLOF),
    detector=ShiTomasiParameters(max_keypoints=500).build_detector(),
)
features = SparseFlow(
    parameters=SparseFlowParameters(),
    detector=SiftParameters().build_detector(),
)

result = default.run(first, second, source_coordinates=known_points)
```

Passing the previous frame's tracked positions is how a multi-frame track is built.

### Filtering keeps the rows

`filtered_by_error` and `filtered_by_bounds` tighten `is_tracked` without dropping rows,
so a result can be filtered and still lined up against the keypoints it came from.
`tracked()` is the explicit step that drops the failures.

```python
usable = result.filtered_by_error(20.0).filtered_by_bounds(height, width)
usable.count  # unchanged
usable.tracked_count  # reduced

only_tracked = usable.tracked()
```

### Statistics over the tracked rows

```python
result.mean_displacement  # (2,), nan when nothing was tracked
result.median_displacement  # (2,), the better choice for global motion
result.displacement_deviation  # (2,)
result.mean_magnitude  # float
result.tracked_ratio  # float in [0, 1]
```

`displacements` and `magnitudes` cover every row, including failures; the statistics
above use the tracked rows only.
