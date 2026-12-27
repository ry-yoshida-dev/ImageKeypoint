# numpy

## Overview

Exact nearest-descriptor search computed as a block-wise matrix product in NumPy, which bounds peak memory and breaks ties towards the lower index.

## Components

| Component | Description |
| --------- | ----------- |
| [`parameter.py`](./parameter.py) | `NumpySearchParameters`, the block size |
| [`searcher.py`](./searcher.py) | `NumpyKnnSearcher`, the searcher |
| [`distance_calculator.py`](./distance_calculator.py) | `DistanceCalculator`, full distance matrices |
| [`gallery_projection.py`](./gallery_projection.py) | `GalleryProjection`, a gallery prepared once for repeated use |
| [`neighbor_block.py`](./neighbor_block.py) | `NeighborBlock`, the neighbours of one slice of query descriptors |

## Examples

```python
from image_keypoint import DistanceCalculator, DistanceMetric

distances = DistanceCalculator(metric=DistanceMetric.L2).compute(query, gallery)  # (M, N)
```
