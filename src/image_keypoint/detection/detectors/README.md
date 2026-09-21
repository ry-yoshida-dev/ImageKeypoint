# detectors

## Overview

Three implementations cover eleven methods. `Feature2DDetector` handles everything
OpenCV drives through a `cv2.Feature2D` instance — SIFT, ORB, BRISK, AKAZE, KAZE, FAST,
AGAST, MSER and SimpleBlob — because from this package's side they differ only in which
factory builds them, which the parameter class already knows, and whether they carry
descriptors.

Harris and Shi-Tomasi share `CornerResponseDetector`. Both score every pixel and then
extract corners from that map, and taking the map directly is what lets them report a
real response per corner, so `max_keypoints` and `top_by_response` mean something for
them.

Each detector implements detection on a prepared image; scaling, masking and the
keypoint cap belong to `Detector`.

## Components

| Component | Description |
| --------- | ----------- |
| [`feature2d.py`](./feature2d.py) | `Feature2DDetector`, for the nine `cv2.Feature2D` methods |
| [`corner_response.py`](./corner_response.py) | `CornerResponseDetector`, thresholding and suppressing a response map |
| [`harris.py`](./harris.py) | `HarrisDetector`, over the `cv2.cornerHarris` response |
| [`shi_tomasi.py`](./shi_tomasi.py) | `ShiTomasiDetector`, over the `cv2.cornerMinEigenVal` response |
| [`feature2d_output.py`](./feature2d_output.py) | `Feature2DOutput`, one `cv2.Feature2D` call's keypoints and descriptors |
| [`keypoint_converter.py`](./keypoint_converter.py) | `Cv2KeypointConverter`, the one-shot conversion out of `cv2.KeyPoint` |

## Examples

### Where the conversion happens

`Cv2KeypointConverter` is the only place `cv2.KeyPoint` is read. It builds all six
columns in a single pass, so the cost is paid once per detection rather than once per
attribute access, and `cv2.KeyPoint` never leaves this directory.

It also translates OpenCV's `-1` orientation sentinel to `nan`, which is what lets
`KeypointArray.is_angle_available` answer correctly for FAST, AGAST and SimpleBlob.

### Corners arrive with their score

```python
from image_keypoint import ShiTomasiParameters

corners = ShiTomasiParameters(max_keypoints=500).build_detector().detect(image)
corners.keypoints.responses  # the minimum eigenvalue, one per corner
```

`cv2.goodFeaturesToTrack` ranks corners by this value but never reports it, so a wrapper
around it has nothing to put in `responses`. Reading `cv2.cornerMinEigenVal` and
extracting the corners here keeps the score.

`response_threshold` plays the part of OpenCV's `qualityLevel` and `non_max_window_size`
that of its `minDistance`. Non-maximum suppression is on by default, which is why one
corner yields one keypoint instead of the cluster of adjacent pixels a bare threshold
produces; `is_non_max_suppressed=False` recovers the raw thresholded map.
