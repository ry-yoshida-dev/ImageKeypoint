# search

## Overview

Nearest-descriptor search. Each method has a parameter class that registers itself for
its `SearchMethod` and builds a search satisfying the `KnnSearch` protocol, which returns
a `KnnMatchArray`. `SearchMethodConfig` names a method and its parameters, as a config
section does, and is what `MatchingParameters.search` holds.

## Components

| Component | Description |
| --------- | ----------- |
| [`method.py`](./method.py) | `SearchMethod`, brute force through OpenCV, block-wise NumPy, or approximate FLANN |
| [`method_config.py`](./method_config.py) | `SearchMethodConfig`, a method and its parameters as written in a config section |
| [`parameter.py`](./parameter.py) | `SearchParameters`, the abstract parameters of a method and their registry |
| [`protocol.py`](./protocol.py) | `KnnSearch`, the protocol every search satisfies |
| [`descriptor_converter.py`](./descriptor_converter.py) | `DescriptorConverter`, the dtype each metric's OpenCV matcher needs |
| [`match_converter.py`](./match_converter.py) | `MatchConverter`, the one-shot conversion out of `cv2.DMatch` |
| [`methods/`](./methods/README.md) | The search of each method and its parameters |

## Examples

```python
from image_keypoint import DistanceMetric, SearchMethod, SearchMethodConfig

search = SearchMethodConfig(SearchMethod.NUMPY, {"block_size": 512}).build_search(
    DistanceMetric.L2
)
neighbors = search.search(query_descriptors, gallery_descriptors, 2)
```
