# parameters

## Overview

Detector configuration, one frozen class per method. Each class validates its settings on
construction and builds the detector it configures, passing every setting to the OpenCV
factory. The enumerations cover the OpenCV constants a method accepts.

## Components

| Component | Description |
| --------- | ----------- |
| [`detection.py`](./detection.py) | `DetectionParameters`, the abstract base holding the shared settings |
| [`feature2d.py`](./feature2d.py) | `Feature2DParameters`, the base for the `cv2.Feature2D` methods, with the BRIEF options |
| [`corner_response.py`](./corner_response.py) | `CornerResponseParameters`, thresholding and suppression for the corner detectors |
| [`sift.py`](./sift.py) | `SiftParameters` |
| [`orb.py`](./orb.py) | `OrbParameters` |
| [`brisk.py`](./brisk.py) | `BriskParameters` |
| [`akaze.py`](./akaze.py) | `AkazeParameters` |
| [`kaze.py`](./kaze.py) | `KazeParameters` |
| [`fast.py`](./fast.py) | `FastParameters` |
| [`agast.py`](./agast.py) | `AgastParameters` |
| [`mser.py`](./mser.py) | `MserParameters` |
| [`simple_blob.py`](./simple_blob.py) | `SimpleBlobParameters` |
| [`harris.py`](./harris.py) | `HarrisParameters` |
| [`shi_tomasi.py`](./shi_tomasi.py) | `ShiTomasiParameters` |
| [`orb_score_type.py`](./orb_score_type.py) | `OrbScoreType`, the measure ORB ranks candidates by |
| [`sift_descriptor_normalization.py`](./sift_descriptor_normalization.py) | `SiftDescriptorNormalization`, OpenCV's descriptors or RootSIFT |
| [`akaze_descriptor_type.py`](./akaze_descriptor_type.py) | `AkazeDescriptorType`, and the descriptor family each implies |
| [`diffusivity.py`](./diffusivity.py) | `Diffusivity`, the conductance function KAZE and AKAZE share |
| [`fast_type.py`](./fast_type.py) | `FastType`, the FAST segment-test neighbourhood |
| [`agast_type.py`](./agast_type.py) | `AgastType`, the AGAST decision tree |

## Examples

```python
import dataclasses

from image_keypoint import HarrisParameters, OrbParameters

parameters = OrbParameters(feature_count=4000, fast_threshold=12)
smaller = dataclasses.replace(parameters, scale_factor=0.5)
detector = smaller.build_detector()

HarrisParameters(aperture_size=4)
# ValueError: aperture_size must be a positive odd number, got 4
```
