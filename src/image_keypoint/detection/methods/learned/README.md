# learned

## Overview

Detectors that are neural networks. They need the `learned` extra, return the same
`DetectionResult` as every other method, and accept the same mask, scale and keypoint cap.

An image is resized so that its longer side is `input_long_side`, and the keypoints are mapped
back to the image. The networks report no size, angle or octave, so those columns are `nan`.
Memory grows with `input_long_side`; lower it when a device runs out.

## Components

| Component | Description |
| --------- | ----------- |
| [`aliked/`](./aliked/README.md) | ALIKED: small and fast, 128-dimensional descriptors (64 for its tiny network) |
| [`disk/`](./disk/README.md) | DISK: one U-Net for scores and 128-dimensional descriptors |
| [`dad/`](./dad/README.md) | DaD: detection only, with an optional DeDoDe descriptor for LoMa |
| [`parameter.py`](./parameter.py) | `LearnedDetectionParameters`, the settings all of them share |
| [`detector.py`](./detector.py) | `LearnedDetector`, prepares the image, runs the network and builds the result |
| [`network_input.py`](./network_input.py) | `NetworkInput`, the resized image and mask, and the way back to image coordinates |
| [`score_map.py`](./score_map.py) | `ScoreMap`, picks peaks from a score per pixel and refines them between pixels |
| [`features.py`](./features.py) | `NetworkFeatures`, what a network found, still in its own pixels |

## Examples

```python
from image_keypoint import AlikedParameters, DadParameters, DedodeModel

result = AlikedParameters(feature_count=1000).build_detector().detect(image)
result.descriptors  # (N, 128) float32

DadParameters().build_detector().detect(image).descriptors  # None
DadParameters(descriptor=DedodeModel.LOMA_B128).build_detector().detect(image).descriptors
```
