# flow

## Overview

Dense and sparse optical flow. Both halves compute on a scaled working pair and return
results in input-frame coordinates, so `scale_factor` is a speed dial that does not
change how results are read.

The two result types are shaped for the question each answers. `DenseFlowResult` is one
`(H, W, 2)` field with sampling and resampling; `SparseFlowResult` is four columns of
length `N`, one row per keypoint the tracker was given, including the failures, so it
stays aligned with whatever produced those keypoints.

The parameter classes are frozen and `image_scaler` is derived from `scale_factor` and
`interpolation` on every read, so the scaler can never describe settings the instance no
longer holds.

`FlowProcessor` owns validation and scaling, and `prepare` hands a scaled pair back as
`PreparedFrames`. It does not own `run`: what a caller may pass differs between the
two, since sparse tracking also accepts the points to track, and a shared `run` that one
half had to work around would be worse than none. Channel conversion is not forced
through `prepare` either, because RLOF needs the same frame in two layouts and deriving
one from the other would convert a grayscale frame twice over to get back where it
started.

## Components

| Component | Description |
| --------- | ----------- |
| [`processor.py`](./processor.py) | `FlowProcessor`, the base class owning validation and scaling |
| [`prepared_frames.py`](./prepared_frames.py) | `PreparedFrames`, a validated pair at the working resolution |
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
