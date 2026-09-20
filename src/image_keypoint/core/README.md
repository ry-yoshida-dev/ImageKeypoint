# core

## Overview

The array containers and conversions every other subpackage is built on. Nothing here
knows about a detection algorithm; `core` can be read on its own.

`KeypointArray` is the central type. It holds a batch of keypoints as six parallel
columns rather than a sequence of objects, which is what makes attribute access a view
and every derived quantity a vectorised expression. `ArrayNormalizer` is the boundary
with OpenCV: the bindings describe their return values loosely, and normalising through
it settles the dtype by conversion instead of by an unchecked assertion.

## Components

| Component | Description |
| --------- | ----------- |
| [`keypoint_array.py`](./keypoint_array.py) | `KeypointArray`, a batch of keypoints held as parallel columns |
| [`keypoint.py`](./keypoint.py) | `Keypoint`, one record, returned by integer indexing |
| [`type_alias.py`](./type_alias.py) | Precisely typed array aliases used throughout the package |
| [`array_normalizer.py`](./array_normalizer.py) | `ArrayNormalizer`, dtype conversions applied at the OpenCV boundary |
| [`image_scaler.py`](./image_scaler.py) | `ImageScaler`, the resize applied before detection and flow |
| [`grayscale_converter.py`](./grayscale_converter.py) | `GrayscaleConverter`, channel conversions for single-channel and colour backends |
| [`image_validator.py`](./image_validator.py) | `ImageValidator`, shape and rank checks for images, masks and frame pairs |
| [`descriptor_kind.py`](./descriptor_kind.py) | `DescriptorKind`, the descriptor family and what follows from it |
| [`distance_metric.py`](./distance_metric.py) | `DistanceMetric`, Euclidean or Hamming |
| [`interpolation.py`](./interpolation.py) | `Interpolation`, resize modes |

## Examples

### Unknown attributes are `nan`, not a sentinel

A detector that reports no orientation leaves the column `nan`, which keeps the absence
visible through any later arithmetic instead of contributing a plausible `-1`.

```python
import numpy as np

from image_keypoint import KeypointArray

corners = KeypointArray.from_coordinates(np.array([[10.0, 20.0], [30.0, 40.0]]))
corners.angles  # array([nan, nan], dtype=float32)
corners.is_angle_available  # False
np.nanmean(corners.angles)  # nan, and obviously so
```

### Selection and masking are array operations

```python
allowed = keypoints.within_mask(region_mask)  # (N,) bool
inside = keypoints.inside_bounds(height, width)  # (N,) bool
kept = keypoints.select(allowed & inside)
```

`select` accepts a boolean mask or integer indices in any order, and returns a new
array; the original is untouched.

### Mapping between resolutions

`ImageScaler` owns both directions of the resize, so a detector scales an image down and
maps its detections back with the same object.

```python
from image_keypoint import ImageScaler, Interpolation

scaler = ImageScaler(scale_factor=0.5, interpolation=Interpolation.AREA)
working_image = scaler.scale_image(image)
working_mask = scaler.scale_mask(mask)  # nearest-neighbour, values 0 or 255
original_space = detected.scaled(scaler.inverse_scale_factor)
```

### One block on disk

```python
np.save("keypoints.npy", keypoints.to_structured_array())
restored = KeypointArray.from_structured_array(np.load("keypoints.npy"))
```
