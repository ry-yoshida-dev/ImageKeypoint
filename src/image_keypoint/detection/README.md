# detection

## Overview

Keypoint detection behind a single result type. Every detector returns a
`DetectionResult` in input-image coordinates, with `nan` in columns the method cannot
measure. Scaling, masking and the keypoint cap are shared by all methods, and each
method's parameter class builds its detector. `DetectionMethodConfig` names a method and
its parameters, as a config section does.

## Components

| Component | Description |
| --------- | ----------- |
| [`method.py`](./method.py) | `DetectionMethod`, the algorithms and the properties that follow from each |
| [`method_config.py`](./method_config.py) | `DetectionMethodConfig`, a method and its parameters as written in a config section |
| [`parameter.py`](./parameter.py) | `DetectionParameters`, the abstract settings every method shares, and the registry of parameter classes |
| [`detector.py`](./detector.py) | `Detector`, the base class owning scaling, masking and the keypoint cap |
| [`protocol.py`](./protocol.py) | `KeypointDetector`, the structural type consumers accept |
| [`result.py`](./result.py) | `DetectionResult`, the single result type for every detector, with the shape of the image it came from |
| [`feature2d/`](./feature2d/README.md) | The detector for the methods OpenCV drives through `cv2.Feature2D` |
| [`methods/`](./methods/README.md) | The parameter classes of every method, grouped by family |

## Examples

```python
from image_keypoint import DetectionMethod, DetectionMethodConfig, FastParameters, SiftParameters

method = DetectionMethod.ORB
detector = method.parameter_class().build_detector()  # OrbParameters
method.descriptor_kind  # DescriptorKind.BINARY

downscaled = SiftParameters(scale_factor=0.5, max_keypoints=2000).build_detector()
result = downscaled.detect(image, mask)  # coordinates in input-image space

brief = FastParameters(is_brief_applied=True).build_detector()
brief.detect(image).descriptor_kind  # DescriptorKind.BINARY

config = DetectionMethodConfig(DetectionMethod.SIFT, {"feature_count": 4000})
config.build_detector().detect(image)
```
