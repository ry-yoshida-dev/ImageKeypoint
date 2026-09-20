# detection

## Overview

Keypoint detection behind a single result type. Whatever the algorithm, `detect` returns
a `DetectionResult`, and columns the algorithm cannot measure are `nan`. Callers never
branch on which kind of detector produced a result.

`Detector` is a template method. It validates the inputs, scales the image and mask to
the working resolution, delegates to the subclass, maps the detections back to
input-image coordinates, re-applies the mask and applies the keypoint cap. Subclasses
implement detection on an already prepared image and nothing else, so scaling and
masking behave identically for all eleven methods — including the OpenCV backends that
ignore the mask argument they are handed, because the mask is applied again at the input
resolution afterwards.

## Components

| Component | Description |
| --------- | ----------- |
| [`detector.py`](./detector.py) | `Detector`, the base class owning scaling, masking and the keypoint cap |
| [`result.py`](./result.py) | `DetectionResult`, the single result type for every detector |
| [`method.py`](./method.py) | `DetectionMethod`, the algorithms and the properties that follow from each |
| [`protocol.py`](./protocol.py) | `KeypointDetection`, the structural type consumers accept |
| [`parameters/`](./parameters/README.md) | Detector configuration classes |
| [`detectors/`](./detectors/README.md) | The three detector implementations |

## Examples

### Picking a method drives the rest of the pipeline

`DetectionMethod` answers the questions a caller would otherwise hard-code.

```python
from image_keypoint import DetectionMethod, KeypointMatcher, MatchingParameters

method = DetectionMethod.ORB
method.descriptor_kind  # DescriptorKind.BINARY
method.is_rotation_invariant  # True
method.parameter_class  # DetectionParameters

detector = method.parameter_class(method=method).build_detector()
matcher = KeypointMatcher(parameters=MatchingParameters(descriptor_kind=method.descriptor_kind))
```

### Detecting on a downscaled image

Detection runs on the scaled image and the coordinates come back in input-image space,
so the scale factor is a speed dial that does not change how results are read.

```python
from image_keypoint import DetectionParameters

detector = DetectionParameters(
    method=DetectionMethod.SIFT,
    scale_factor=0.5,
    max_keypoints=2000,
).build_detector()

result = detector.detect(image)
assert bool(result.keypoints.inside_bounds(*image.shape[:2]).all())
```

### Corner detectors

Harris and Shi-Tomasi need their own parameter classes; calling `build_detector` on the
base class with those methods raises rather than guessing.

```python
from image_keypoint import HarrisParameters, ShiTomasiParameters

harris = HarrisParameters(response_threshold=0.02).build_detector().detect(image)
harris.keypoints.responses  # the corner response, so top_by_response is meaningful

corners = ShiTomasiParameters(max_corners=500, min_distance=7.0).build_detector()
corners.detect(image)
```

Harris applies non-maximum suppression by default, which is why one corner yields one
keypoint instead of the cluster of adjacent pixels a bare threshold produces. Turn it
off with `is_non_max_suppressed=False` to recover the raw thresholded map.

### Descriptors for a detector that has none

```python
brief = DetectionParameters(
    method=DetectionMethod.FAST,
    is_brief_applied=True,
).build_detector()

result = brief.detect(image)
result.descriptor_kind  # DescriptorKind.BINARY
```

`DetectionResult.descriptor_kind` reads the stored dtype rather than the method's native
family, so it reports `BINARY` here even though `DetectionMethod.FAST.descriptor_kind`
is `NONE`.

### Accepting any detector

Consumers depend on the `KeypointDetection` protocol, not on a base class, so a caller's
own implementation is accepted alongside the ones in this package.

```python
from image_keypoint import KeypointDetection, SparseFlow, SparseFlowParameters


def track_with(detector: KeypointDetection) -> None:
    SparseFlow(parameters=SparseFlowParameters(), detector=detector).run(first, second)
```
