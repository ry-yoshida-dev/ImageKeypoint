# image_processing

## Overview

The OpenCV image boundary, kept in one place so that no detector, matcher or flow
processor calls `cv2` for a resize, a channel conversion or a dtype fix of its own.

`ArrayNormalizer` is the reason the boundary is worth naming: the bindings describe
their return values loosely, and normalising through it settles the dtype by conversion
instead of by an unchecked assertion. `ImageScaler` owns both directions of a resize, so
the stage that scales an image down is also what maps its detections back.

Nothing here knows what a keypoint is.

## Components

| Component | Description |
| --------- | ----------- |
| [`scaler.py`](./scaler.py) | `ImageScaler`, the resize applied before detection and flow, and its inverse |
| [`interpolation.py`](./interpolation.py) | `Interpolation`, the resize modes `ImageScaler` accepts |
| [`grayscale.py`](./grayscale.py) | `GrayscaleConverter`, channel conversions for single-channel and colour backends |
| [`validator.py`](./validator.py) | `ImageValidator`, shape and rank checks for images, masks and frame pairs |
| [`normalizer.py`](./normalizer.py) | `ArrayNormalizer`, dtype conversions applied at the OpenCV boundary |

## Examples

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

Masks always resample with nearest-neighbour sampling, whatever `interpolation` says, so
a boundary pixel stays either inside the region or outside it.
