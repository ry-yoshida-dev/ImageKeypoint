# dense

## Overview

Per-pixel optical flow from `cv2.calcOpticalFlowFarneback`, returned as an immutable
`(H, W, 2)` field that can be sampled, masked and resized.

## Components

| Component | Description |
| --------- | ----------- |
| [`processor.py`](./processor.py) | `FarnebackFlowProcessor`, the dense flow processor |
| [`parameter.py`](./parameter.py) | `FarnebackParameters` |
| [`result.py`](./result.py) | `DenseFlowResult`, the flow field and its derived quantities |
| [`polar.py`](./polar.py) | `FlowPolar`, the field as length and direction per pixel |
| [`cartesian.py`](./cartesian.py) | `FlowCartesian`, the field as its two displacement channels |

## Examples

```python
import numpy as np

from image_keypoint import FarnebackFlowProcessor, FarnebackParameters

result = FarnebackFlowProcessor(parameters=FarnebackParameters(scale_factor=0.5)).run(first, second)
polar = result.to_polar()  # magnitudes and angles in one pass
displacements = result.select(region_mask)  # (K, 2) for the masked pixels
result.sample(np.array([[10.5, 20.5]], dtype=np.float32))  # bilinear, (1, 2)
```
