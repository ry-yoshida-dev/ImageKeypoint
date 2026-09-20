# detectors

## Overview

Three implementations cover eleven methods. `Feature2DDetector` handles everything
OpenCV drives through a `cv2.Feature2D` instance — SIFT, ORB, BRISK, AKAZE, KAZE, FAST,
AGAST, MSER and SimpleBlob — because from this package's side they differ only in which
factory builds them and whether they carry descriptors. Harris and Shi-Tomasi call free
functions and have a class each.

Each detector implements detection on a prepared image; scaling, masking and the
keypoint cap belong to `Detector`.

## Components

| Component | Description |
| --------- | ----------- |
| [`feature2d.py`](./feature2d.py) | `Feature2DDetector`, for the nine `cv2.Feature2D` methods |
| [`harris.py`](./harris.py) | `HarrisDetector`, thresholding the `cv2.cornerHarris` response |
| [`shi_tomasi.py`](./shi_tomasi.py) | `ShiTomasiDetector`, wrapping `cv2.goodFeaturesToTrack` |
| [`backend_resolver.py`](./backend_resolver.py) | `Feature2DResolver`, locating OpenCV factories across builds |
| [`keypoint_converter.py`](./keypoint_converter.py) | `Cv2KeypointConverter`, the one-shot conversion out of `cv2.KeyPoint` |

## Examples

### Where the conversion happens

`Cv2KeypointConverter` is the only place `cv2.KeyPoint` is read. It builds all six
columns in a single pass, so the cost is paid once per detection rather than once per
attribute access, and `cv2.KeyPoint` never leaves this directory.

It also translates OpenCV's `-1` orientation sentinel to `nan`, which is what lets
`KeypointArray.is_angle_available` answer correctly for FAST, AGAST and SimpleBlob.

### Locating factories across OpenCV versions

OpenCV 5.0 moved BRISK, KAZE, AKAZE, AGAST and BRIEF into `cv2.xfeatures2d`.
`Feature2DResolver` looks in both namespaces, so the same code works on OpenCV 4 and 5:

```python
from image_keypoint import DetectionMethod, DetectionParameters

for method in (DetectionMethod.BRISK, DetectionMethod.AKAZE, DetectionMethod.KAZE):
    DetectionParameters(method=method).build_detector().detect(image)
```

A build without the `xfeatures2d` module raises at construction, naming the missing
factory and the installed OpenCV version, rather than failing at import time or
reporting a bare `AttributeError`.
