# geometry

## Overview

Robust geometric verification of matched coordinates: fit a fundamental matrix or a
homography and classify each correspondence as inlier or outlier. The fitted matrix is
returned alongside the inlier mask. `MatchedDetections.estimate_geometry` and
`MatchedDetections.filter_outliers` are the usual entry points.

## Components

| Component | Description |
| --------- | ----------- |
| [`model_fitter.py`](./model_fitter.py) | `GeometricModelFitter`, the fitting entry point |
| [`estimation.py`](./estimation.py) | `GeometricEstimation`, the fitted matrix and inlier mask |
| [`model.py`](./model.py) | `GeometricModel`, fundamental matrix or homography |
| [`estimator.py`](./estimator.py) | `RobustEstimator`, the robust fitting schemes |

## Examples

```python
from image_keypoint import GeometricModel, GeometricModelFitter, RobustEstimator

estimation = GeometricModelFitter(
    model=GeometricModel.HOMOGRAPHY,
    estimator=RobustEstimator.MAGSAC,
    threshold=3.0,
).estimate(query_coordinates, gallery_coordinates)
estimation.matrix  # (3, 3), ready for cv2.warpPerspective
estimation.is_inlier  # (M,) bool
```
