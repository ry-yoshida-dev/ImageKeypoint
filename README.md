# ImageKeypoint

## Overview

ImageKeypoint performs keypoint detection, descriptor matching, geometric verification
and optical flow on an OpenCV backend, and returns every result as NumPy arrays. It
rewrites [OpenCVKeypoint](https://github.com/ry-yoshida-dev/OpenCVKeypoint) around
column-oriented, immutable result types.

| Method | Type | Descriptor | Parameter class |
| ------ | ---- | ---------- | --------------- |
| `SIFT` | Feature | float | `SiftParameters` |
| `KAZE` | Feature | float | `KazeParameters` |
| `ORB` | Feature | binary | `OrbParameters` |
| `BRISK` | Feature | binary | `BriskParameters` |
| `AKAZE` | Feature | binary (MLDB) or float | `AkazeParameters` |
| `FAST` | Corner | BRIEF (optional) | `FastParameters` |
| `AGAST` | Corner | BRIEF (optional) | `AgastParameters` |
| `MSER` | Region | BRIEF (optional) | `MserParameters` |
| `SIMPLE_BLOB` | Blob | BRIEF (optional) | `SimpleBlobParameters` |
| `HARRIS` | Corner | — | `HarrisParameters` |
| `SHI_TOMASI` | Corner | — | `ShiTomasiParameters` |

BRISK, KAZE, AKAZE, AGAST and BRIEF need an OpenCV build with the `opencv_contrib`
`xfeatures2d` module on OpenCV 5.

## Installation

Python 3.12 or newer.

```bash
pip install .
```

## Usage

```python
import cv2

from image_keypoint import (
    DetectionMethod,
    FarnebackFlow,
    FarnebackParameters,
    GeometricModel,
    KeypointMatcher,
    MatchDrawer,
    MatchingParameters,
    SiftParameters,
    SparseFlow,
    SparseFlowParameters,
)

query_image = cv2.imread("query.png", cv2.IMREAD_GRAYSCALE)
gallery_image = cv2.imread("gallery.png", cv2.IMREAD_GRAYSCALE)

detector = SiftParameters(feature_count=4000).build_detector()
query = detector.detect(query_image)
gallery = detector.detect(gallery_image)

matcher = KeypointMatcher(
    parameters=MatchingParameters(descriptor_kind=DetectionMethod.SIFT.descriptor_kind)
)
pair = matcher.match(query, gallery)
estimation = pair.estimate_geometry(model=GeometricModel.HOMOGRAPHY)
inliers = pair.select(estimation.is_inlier)
cv2.imwrite("matches.png", MatchDrawer(max_matches=100).draw(query_image, gallery_image, inliers))

dense = FarnebackFlow(parameters=FarnebackParameters(scale_factor=0.5)).run(
    query_image, gallery_image
)
sparse = SparseFlow(parameters=SparseFlowParameters()).run(query_image, gallery_image)
print(dense.mean_displacement, sparse.median_displacement)
```
