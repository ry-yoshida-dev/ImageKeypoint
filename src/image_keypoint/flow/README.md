# flow

## Overview

Dense and sparse optical flow. Both halves compute on a scaled working pair and return
results in input-frame coordinates, so `scale_factor` is a speed dial that does not
change how results are read.

The two result types are shaped for the question each answers. `DenseFlowResult` is one
`(H, W, 2)` field with sampling and resampling; `SparseFlowResult` is four columns of
length `N`, one row per keypoint the tracker was given, including the failures, so it
stays aligned with whatever produced those keypoints.

## Components

| Component | Description |
| --------- | ----------- |
| [`processor.py`](./processor.py) | `FlowProcessor`, the base class owning validation and scaling |
| [`parameter.py`](./parameter.py) | `FlowParameters`, the settings both halves share |
| [`dense/`](./dense/README.md) | Farneback dense flow |
| [`sparse/`](./sparse/README.md) | Lucas-Kanade and RLOF sparse tracking |

## Examples

### Dense and sparse side by side

```python
from image_keypoint import (
    FarnebackFlow,
    FarnebackParameters,
    SparseFlow,
    SparseFlowParameters,
)

dense = FarnebackFlow(parameters=FarnebackParameters(scale_factor=0.5)).run(first, second)
dense.flow.shape  # (H, W, 2) at the input resolution
dense.mean_displacement  # (2,)

sparse = SparseFlow(parameters=SparseFlowParameters()).run(first, second)
sparse.tracked_count
sparse.median_displacement  # (2,), over the tracked rows only
```
