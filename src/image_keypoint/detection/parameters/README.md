# parameters

## Overview

Detector configuration. Each method has its own class, so the options this package
accepts are the options its OpenCV backend accepts: a value set here reaches the factory
call. Each class validates its own settings on construction, so an impossible
combination fails where it is written rather than inside OpenCV, and each builds the
detector it configures.

The classes are frozen. A detector reads some settings when it is built and others on
every call, so a configuration that could be edited afterwards would have some edits
take effect and others silently not. Build a new one instead — they compare and hash by
value, so an edited copy is `dataclasses.replace(parameters, scale_factor=0.5)`.

`DetectionParameters` is abstract and carries what every detector shares — method, scale
factor, interpolation and the keypoint cap. `Feature2DParameters` adds the BRIEF options
and the `backend_arguments` hook the nine `cv2.Feature2D` methods fill in.
`CornerResponseParameters` adds the thresholding and non-maximum suppression settings
that Harris and Shi-Tomasi share.

```text
DetectionParameters
├── Feature2DParameters ── Sift, Orb, Brisk, Akaze, Kaze, Fast, Agast, Mser, SimpleBlob
└── CornerResponseParameters ── Harris, ShiTomasi
```

The enumerations alongside them cover the OpenCV constants a method accepts, which keeps
integer flags out of the call sites and the choices discoverable.

## Components

| Component | Description |
| --------- | ----------- |
| [`detection.py`](./detection.py) | `DetectionParameters`, the abstract base holding the shared settings |
| [`feature2d.py`](./feature2d.py) | `Feature2DParameters`, the base for the `cv2.Feature2D` methods |
| [`corner_response.py`](./corner_response.py) | `CornerResponseParameters`, thresholding and suppression for the corner detectors |
| [`sift.py`](./sift.py) | `SiftParameters` |
| [`orb.py`](./orb.py) | `OrbParameters` |
| [`brisk.py`](./brisk.py) | `BriskParameters` |
| [`akaze.py`](./akaze.py) | `AkazeParameters` |
| [`kaze.py`](./kaze.py) | `KazeParameters` |
| [`fast.py`](./fast.py) | `FastParameters` |
| [`agast.py`](./agast.py) | `AgastParameters` |
| [`mser.py`](./mser.py) | `MserParameters` |
| [`simple_blob.py`](./simple_blob.py) | `SimpleBlobParameters`, configured through a parameter object rather than keywords |
| [`harris.py`](./harris.py) | `HarrisParameters` |
| [`shi_tomasi.py`](./shi_tomasi.py) | `ShiTomasiParameters` |
| [`orb_score_type.py`](./orb_score_type.py) | `OrbScoreType`, the measure ORB ranks candidates by |
| [`akaze_descriptor_type.py`](./akaze_descriptor_type.py) | `AkazeDescriptorType`, and the descriptor family each implies |
| [`diffusivity.py`](./diffusivity.py) | `Diffusivity`, the conductance function KAZE and AKAZE share |
| [`fast_type.py`](./fast_type.py) | `FastType`, the FAST segment-test neighbourhood |
| [`agast_type.py`](./agast_type.py) | `AgastType`, the AGAST decision tree |

## Examples

### Every setting reaches the backend

```python
from image_keypoint import OrbParameters, SiftParameters

OrbParameters(feature_count=4000).build_detector().detect(image)  # 4000, not 500
SiftParameters(contrast_threshold=0.01).build_detector().detect(image)
```

ORB caps its own output at `feature_count`, so that is the cap that matters. Raising
`max_keypoints` cannot recover features ORB never produced; `max_keypoints` trims the
result this package returns, and belongs to the methods with no budget of their own.

Setting `max_keypoints` also orders the result by descending response, because a cap is
answered by ranking and the ranking is kept. That holds whether or not the cap binds, so
the order does not change under the caller when a detector happens to find fewer
keypoints than its cap. Without a cap the result keeps detector order.

### Validation happens on construction

```python
from image_keypoint import DetectionMethod, HarrisParameters, SiftParameters

SiftParameters(scale_factor=0.0)
# ValueError: scale_factor must be positive, got 0.0

SiftParameters(is_brief_applied=True)
# ValueError: BRIEF descriptors are not available for SIFT. Supported methods: ...

HarrisParameters(aperture_size=4)
# ValueError: aperture_size must be a positive odd number, got 4

HarrisParameters(method=DetectionMethod.SIFT)
# ValueError: HarrisParameters configures Harris, got method=SIFT
```

OpenCVKeypoint warned and silently corrected several of these. Rejecting them means a
misconfiguration cannot reach a detection run and be mistaken for a poor result.

### Choosing a class from a method

```python
from image_keypoint import DetectionMethod

parameters = DetectionMethod.AKAZE.parameter_class()  # AkazeParameters
detector = parameters.build_detector()
```

`build_detector` on a concrete class is typed as that class's own detector, so
`HarrisParameters().build_detector()` is a `HarrisDetector` rather than a protocol.
