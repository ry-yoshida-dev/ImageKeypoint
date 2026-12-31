# image_processing

## Overview

Checks and dtype conversions at the OpenCV boundary, kept in one place for detectors,
matchers and flow processors. Resizing and channel conversion come from
[ImageTools](https://github.com/ry-yoshida-dev/ImageTools).

## Components

| Component | Description |
| --------- | ----------- |
| [`validator.py`](./validator.py) | `ImageValidator`, shape and rank checks for images, masks and frame pairs |
| [`normalizer.py`](./normalizer.py) | `ArrayNormalizer`, dtype conversions applied at the OpenCV boundary |
