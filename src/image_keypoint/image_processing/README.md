# image_processing

## Overview

The OpenCV image boundary: resizing, channel conversion, shape validation and dtype
normalisation, kept in one place so that detectors, matchers and flow processors do not
call `cv2` for these themselves.

## Components

| Component | Description |
| --------- | ----------- |
| [`scaler.py`](./scaler.py) | `ImageScaler`, the resize applied before detection and flow, and its inverse |
| [`interpolation.py`](./interpolation.py) | `Interpolation`, the resize modes `ImageScaler` accepts |
| [`channel_converter.py`](./channel_converter.py) | `ChannelConverter`, channel conversions for single-channel and colour backends |
| [`validator.py`](./validator.py) | `ImageValidator`, shape and rank checks for images, masks and frame pairs |
| [`normalizer.py`](./normalizer.py) | `ArrayNormalizer`, dtype conversions applied at the OpenCV boundary |
