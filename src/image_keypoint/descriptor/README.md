# descriptor

## Overview

Descriptor families and how two descriptors are compared. Detection produces a
`DescriptorKind` and matching consumes it; the kind settles the distance metric, the
dtype and whether a result can be matched at all.

## Components

| Component | Description |
| --------- | ----------- |
| [`kind.py`](./kind.py) | `DescriptorKind`, the descriptor family and what follows from it |
| [`distance_metric.py`](./distance_metric.py) | `DistanceMetric`, Euclidean or Hamming |

## Examples

```python
from image_keypoint import DescriptorKind

DescriptorKind.BINARY.distance_metric  # DistanceMetric.HAMMING
DescriptorKind.BINARY.numpy_dtype  # dtype('uint8')
DescriptorKind.NONE.is_matchable  # False
```
