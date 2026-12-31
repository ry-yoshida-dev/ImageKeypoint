# ImageKeypoint

## Overview

ImageKeypoint performs keypoint detection, descriptor matching, geometric verification
and optical flow on an OpenCV backend, and returns every result as NumPy arrays. It
rewrites [OpenCVKeypoint](https://github.com/ry-yoshida-dev/OpenCVKeypoint) around
column-oriented, immutable result types.

| Detection family | Methods | Descriptors |
| ---------------- | ------- | ----------- |
| [Scale invariant](src/image_keypoint/detection/methods/scale_invariant/README.md) | SIFT, KAZE, AKAZE, ORB, BRISK | float (SIFT, KAZE), binary (ORB, BRISK), either (AKAZE) |
| [Segment test](src/image_keypoint/detection/methods/segment_test/README.md) | FAST, AGAST | BRIEF (optional) |
| [Region](src/image_keypoint/detection/methods/region/README.md) | MSER, SimpleBlob | BRIEF (optional) |
| [Corner response](src/image_keypoint/detection/methods/corner_response/README.md) | Harris, Shi-Tomasi | none |
| [Learned](src/image_keypoint/detection/methods/learned/README.md) (optional) | ALIKED, DISK, DaD | float (DaD: optional DeDoDe) |

Descriptors are matched by a nearest-descriptor search, or by one of the optional
[learned matchers](src/image_keypoint/matching/learned/README.md), LightGlue and LoMa.

BRISK, KAZE, AKAZE, AGAST and BRIEF need an OpenCV build with the `opencv_contrib`
`xfeatures2d` module on OpenCV 5.

## Installation

Python 3.12 or newer.

```bash
pip install .
```

The learned detectors and matchers need more packages, which are an optional extra. From a checkout:

```bash
uv sync --extra learned
```

## Usage

```python
import cv2

from image_keypoint import (
    DetectionMethod,
    FarnebackFlowProcessor,
    FarnebackParameters,
    GeometricModel,
    KeypointMatcher,
    MatchDrawer,
    MatchingParameters,
    SiftParameters,
    SparseFlowProcessor,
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
matched = matcher.match(query, gallery)
estimation = matched.estimate_geometry(model=GeometricModel.HOMOGRAPHY)
inliers = matched.select(estimation.is_inlier)
cv2.imwrite("matches.png", MatchDrawer(max_matches=100).draw(query_image, gallery_image, inliers))

dense = FarnebackFlowProcessor(parameters=FarnebackParameters(scale_factor=0.5)).run(
    query_image, gallery_image
)
sparse = SparseFlowProcessor(parameters=SparseFlowParameters()).run(query_image, gallery_image)
print(dense.mean_displacement, sparse.median_displacement)
```

With the `learned` extra, detection and matching are two separate steps as well:

```python
from image_keypoint import AlikedParameters, LightGlueModel, LightGlueParameters

detector = AlikedParameters().build_detector()
matcher = LightGlueParameters(model=LightGlueModel.ALIKED).build_matcher()
matched = matcher.match(detector.detect(query_image), detector.detect(gallery_image))
```

Weights are downloaded on first use. Their licenses are in
[THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES).

Every settings class builds from a config section through DataclassInitializer or
DictConfigHandler. Detection and the descriptor search name a method and its parameters;
start from the YAML presets in [src/image_keypoint/config/](src/image_keypoint/config/README.md):

```python
from dataclass_initializer import DataclassInitializer

from image_keypoint import DetectionMethodConfig, MatchingParameters

detector = DataclassInitializer.build(
    DetectionMethodConfig, {"method": "ORB", "parameters": {"feature_count": 4000}}
).build_detector()
parameters = DataclassInitializer.build(
    MatchingParameters,
    {"descriptor_kind": "binary", "search": {"method": "flann", "parameters": {"checks": 100}}},
)
```
