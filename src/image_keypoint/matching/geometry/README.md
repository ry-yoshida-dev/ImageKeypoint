# geometry

## Overview

Robust geometric verification of matched coordinates: fit a fundamental matrix or a
homography, and classify each correspondence as inlier or outlier.

The fitted matrix is returned alongside the inlier mask rather than discarded. A
homography estimated to reject outliers is also the transform that aligns the two
images, so throwing it away forces a caller to fit it twice.

## Components

| Component | Description |
| --------- | ----------- |
| [`outlier_filter.py`](./outlier_filter.py) | `OutlierFilter`, the fitting entry point |
| [`estimation.py`](./estimation.py) | `GeometricEstimation`, the fitted matrix and inlier mask |
| [`model.py`](./model.py) | `GeometricModel`, fundamental matrix or homography |
| [`estimator.py`](./estimator.py) | `RobustEstimator`, the robust fitting schemes |

## Examples

### Fitting and reusing the model

```python
from image_keypoint import GeometricModel, OutlierFilter, RobustEstimator

estimation = OutlierFilter(
    model=GeometricModel.HOMOGRAPHY,
    estimator=RobustEstimator.MAGSAC,
    threshold=3.0,
).estimate(query_coordinates, gallery_coordinates)

estimation.inlier_count
estimation.inlier_ratio
estimation.matrix  # (3, 3), ready for cv2.warpPerspective
estimation.is_inlier  # (M,) bool, aligned with the input correspondences
```

`MatchedPair.estimate_geometry` and `MatchedPair.filter_outliers` are the usual way in;
reach for `OutlierFilter` directly when the coordinates come from somewhere else.

### `MAGSAC` means MAGSAC

`cv2.MAGSAC` and `cv2.FM_8POINT` are both `2`, so passing the former to
`cv2.findFundamentalMat` selects the plain eight-point solver — a silent downgrade, not
an error. `RobustEstimator.MAGSAC` resolves to `cv2.USAC_MAGSAC` for both models.

### Failure is an error, not a shrug

Too few correspondences for the model raises `ValueError`, and a scheme that finds no
consistent model raises `RuntimeError` naming the correspondence count and threshold.
OpenCVKeypoint warned and returned the unfiltered matches, which is indistinguishable
downstream from a filter that accepted everything.

```python
pair.filter_outliers(model=GeometricModel.HOMOGRAPHY)
# ValueError: fitting a homography needs at least 4 correspondences, got 3
```
