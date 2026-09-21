# dense

## Overview

Per-pixel optical flow from `cv2.calcOpticalFlowFarneback`.

`DenseFlowResult` is immutable and knows how to move between resolutions.
`resized_to` rescales the grid and the displacement vectors together, and scales the
horizontal and vertical components independently, so the field stays correct under a
non-uniform resize. That is what maps a field computed on a downscaled pair back to the
input resolution.

## Components

| Component | Description |
| --------- | ----------- |
| [`processor.py`](./processor.py) | `FarnebackFlow`, the dense flow processor |
| [`parameter.py`](./parameter.py) | `FarnebackParameters` |
| [`result.py`](./result.py) | `DenseFlowResult`, the flow field and its derived quantities |
| [`polar.py`](./polar.py) | `FlowPolar`, the field as length and direction per pixel |
| [`cartesian.py`](./cartesian.py) | `FlowCartesian`, the field as its two displacement channels |

## Examples

### Reading the field

```python
result.horizontal  # (H, W) view
result.vertical  # (H, W) view
result.magnitudes  # (H, W)
result.angles  # (H, W), degrees in [0, 360)
result.mean_displacement
```

Length and direction come from the same pass over the field, so ask for both at once
when both are wanted — which is what rendering a flow field needs:

```python
polar = result.to_polar()
polar.magnitudes, polar.angles
```

### Masks are applied to the result

Farneback estimates a displacement everywhere and has no way to restrict that to a
region, so a mask passed to `run` is validated and then ignored. Apply it afterwards:

```python
displacements = result.select(region_mask)  # (K, 2) for the K masked pixels
```

This is stated rather than warned about, because a `UserWarning` per frame is noise in a
video loop.

### Sampling at sub-pixel positions

```python
import numpy as np

points = np.array([[10.5, 20.5], [80.0, 90.0]], dtype=np.float32)
result.sample(points)  # (2, 2), bilinearly interpolated
```

Positions outside the field take the nearest border value rather than raising, which is
what a tracking loop near the frame edge wants.
