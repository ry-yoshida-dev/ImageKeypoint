# descriptor

## Overview

What a descriptor is and how two of them are compared. Detection produces a
`DescriptorKind`, matching consumes it, and neither side has to agree on a convention
beyond this package.

`DescriptorKind` is the deciding type: the family a detector emits settles the distance
metric, the dtype the backends expect, and whether the result can be matched at all.
`DistanceMetric` lives beside it rather than in `matching`, because
`DescriptorKind.distance_metric` derives one from the other — putting the metric under
`matching` would make this package depend on a stage above it.

## Components

| Component | Description |
| --------- | ----------- |
| [`kind.py`](./kind.py) | `DescriptorKind`, the descriptor family and what follows from it |
| [`distance_metric.py`](./distance_metric.py) | `DistanceMetric`, Euclidean or Hamming |

## Examples

### The kind decides the comparison

```python
from image_keypoint import DescriptorKind

kind = DescriptorKind.BINARY
kind.distance_metric  # DistanceMetric.HAMMING
kind.numpy_dtype  # dtype('uint8')
kind.is_matchable  # True

DescriptorKind.NONE.is_matchable  # False, a corner detector emits no descriptors
```

`DescriptorKind.of_descriptors` recovers the kind from an array, so a result loaded from
disk reports the same kind as one that came straight from a detector.
