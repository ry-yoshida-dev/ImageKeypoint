# learned

## Overview

Matchers that are neural networks. They need the `learned` extra. Unlike `KeypointMatcher`, which
compares descriptors alone, they also read where the keypoints lie, and look at both images at
once. They take two `DetectionResult`s and return the same `MatchedDetections`, whose distances
are one minus the confidence of the network.

A matcher only works with the detector it was trained on. A wrong method or descriptor length is
an error, but descriptors of the same method and length from other weights cannot be told apart.

## Components

| Component | Description |
| --------- | ----------- |
| [`method.py`](./method.py) | `LearnedMatchingMethod`, the available networks |
| [`method_config.py`](./method_config.py) | `LearnedMatchingMethodConfig`, a method and its parameters as written in a config section |
| [`parameter.py`](./parameter.py) | `LearnedMatchingParameters`, the settings all of them share |
| [`matcher.py`](./matcher.py) | `LearnedMatcher`, checks the detections, runs the network and builds the matches |
| [`image_features.py`](./image_features.py) | `ImageFeatures`, the keypoints of one image as a network reads them |
| [`network/`](./network/README.md) | Layers both networks are made of |
| [`methods/`](./methods/README.md) | One folder per network |

## Examples

```python
from image_keypoint import AlikedParameters, LightGlueModel, LightGlueParameters

detector = AlikedParameters().build_detector()
matcher = LightGlueParameters(model=LightGlueModel.ALIKED).build_matcher()
matched = matcher.match(detector.detect(query_image), detector.detect(gallery_image))
confidences = 1 - matched.matches.distances
```
