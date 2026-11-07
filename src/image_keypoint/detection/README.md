# detection

## Overview

Keypoint detection behind a single result type. Every detector returns a
`DetectionResult` in input-image coordinates, with `nan` in columns the method cannot
measure. Scaling, masking and the keypoint cap are shared by all methods, and each
method's parameter class builds its OpenCV backend.

## Components

| Component | Description |
| --------- | ----------- |
| [`detector.py`](./detector.py) | `Detector`, the base class owning scaling, masking and the keypoint cap |
| [`result.py`](./result.py) | `DetectionResult`, the single result type for every detector |
| [`method.py`](./method.py) | `DetectionMethod`, the algorithms and the properties that follow from each |
| [`protocol.py`](./protocol.py) | `KeypointDetection`, the structural type consumers accept |
| [`cv2_lookup.py`](./cv2_lookup.py) | `Cv2Lookup`, attribute lookup spanning `cv2` and `cv2.xfeatures2d` |
| [`backend_resolver.py`](./backend_resolver.py) | `Feature2DResolver`, instantiating OpenCV factories across builds |
| [`parameters/`](./parameters/README.md) | Detector configuration classes, one per method |
| [`detectors/`](./detectors/README.md) | The detector implementations |

## Examples

```python
from image_keypoint import DetectionMethod, FastParameters, SiftParameters

method = DetectionMethod.ORB
detector = method.parameter_class().build_detector()  # OrbParameters
method.descriptor_kind  # DescriptorKind.BINARY

downscaled = SiftParameters(scale_factor=0.5, max_keypoints=2000).build_detector()
result = downscaled.detect(image, mask)  # coordinates in input-image space

brief = FastParameters(is_brief_applied=True).build_detector()
brief.detect(image).descriptor_kind  # DescriptorKind.BINARY
```
