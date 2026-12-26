# sift

## Overview

Scale-invariant feature transform, with float descriptors that can be normalized as RootSIFT.

## Components

| Component | Description |
| --------- | ----------- |
| [`parameter.py`](./parameter.py) | `SiftParameters`, the settings of `cv2.SIFT_create` |
| [`descriptor_normalization.py`](./descriptor_normalization.py) | `SiftDescriptorNormalization`, OpenCV's descriptors or RootSIFT |
