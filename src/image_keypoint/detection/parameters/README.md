# parameters

## Overview

Detector configuration. Each class validates its own settings on construction, so an
impossible combination fails where it is written rather than inside OpenCV, and each
builds the detector it configures.

`DetectionParameters` carries the settings every detector shares — method, scale factor,
interpolation, the BRIEF flag and the keypoint cap — and is also the complete
configuration of the nine `cv2.Feature2D` methods. The two corner detectors extend it.

## Components

| Component | Description |
| --------- | ----------- |
| [`detection.py`](./detection.py) | `DetectionParameters`, shared settings and the `cv2.Feature2D` configuration |
| [`harris.py`](./harris.py) | `HarrisParameters`, including the non-maximum suppression settings |
| [`shi_tomasi.py`](./shi_tomasi.py) | `ShiTomasiParameters` for `cv2.goodFeaturesToTrack` |

## Examples

### Validation happens on construction

```python
from image_keypoint import DetectionMethod, DetectionParameters, HarrisParameters

DetectionParameters(scale_factor=0.0)
# ValueError: scale_factor must be positive, got 0.0

DetectionParameters(method=DetectionMethod.SIFT, is_brief_applied=True)
# ValueError: BRIEF descriptors are not available for SIFT. Supported methods: ...

HarrisParameters(aperture_size=4)
# ValueError: aperture_size must be a positive odd number, got 4

HarrisParameters(method=DetectionMethod.SIFT)
# ValueError: HarrisParameters configures Harris, got method=SIFT
```

OpenCVKeypoint warned and silently corrected several of these. Rejecting them means a
misconfiguration cannot reach a detection run and be mistaken for a poor result.

### Building the detector

```python
detector = HarrisParameters(block_size=3, response_threshold=0.05).build_detector()
```

`build_detector` on the base class is typed as the `KeypointDetection` protocol so that
the subclasses can narrow it to their own detector types. Instantiate
`Feature2DDetector` directly when the concrete type is needed.
