# backends

## Overview

Nearest-descriptor search. Each backend satisfies the `KnnSearch` protocol and returns a
`KnnMatchArray`: `cv2.BFMatcher` (the default), an exact block-wise NumPy search, or
approximate FLANN.

## Components

| Component | Description |
| --------- | ----------- |
| [`search.py`](./search.py) | `KnnSearch`, the protocol all backends satisfy |
| [`brute_force.py`](./brute_force.py) | `BruteForceKnnSearch`, exact search through `cv2.BFMatcher` |
| [`numpy_brute_force.py`](./numpy_brute_force.py) | `NumpyKnnSearch`, exact search as a chunked matrix product |
| [`neighbor_block.py`](./neighbor_block.py) | `NeighborBlock`, the neighbours of one slice of query descriptors |
| [`distance_calculator.py`](./distance_calculator.py) | `DistanceCalculator`, full distance matrices |
| [`gallery_projection.py`](./gallery_projection.py) | `GalleryProjection`, a gallery prepared once for repeated use |
| [`flann.py`](./flann.py) | `FlannKnnSearch`, approximate search through FLANN |
| [`descriptor_converter.py`](./descriptor_converter.py) | `DescriptorConverter`, the dtype each metric's matcher needs |
| [`match_converter.py`](./match_converter.py) | `Cv2MatchConverter`, the one-shot conversion out of `cv2.DMatch` |

## Examples

```python
from image_keypoint import DistanceCalculator, DistanceMetric

distances = DistanceCalculator(metric=DistanceMetric.L2).compute(query, gallery)  # (M, N)
```
