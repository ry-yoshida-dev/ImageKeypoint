# matching

## Overview

Descriptor matching from raw descriptors to a geometrically verified match set.
`KeypointMatcher` retrieves neighbours, applies the ratio test or nearest neighbour,
optional cross-checking and a distance bound, and returns a `MatchedPair`. Matches are
index arrays throughout, so every filter is an array expression.

## Components

| Component | Description |
| --------- | ----------- |
| [`matcher.py`](./matcher.py) | `KeypointMatcher`, the search-and-filter pipeline |
| [`parameter.py`](./parameter.py) | `MatchingParameters`, the full configuration of a run |
| [`match_array.py`](./match_array.py) | `MatchArray`, one-to-one matches as index columns |
| [`knn_match_array.py`](./knn_match_array.py) | `KnnMatchArray`, the `k` neighbours per query, and the ratio test |
| [`matched_pair.py`](./matched_pair.py) | `MatchedPair`, two detection results plus the matches between them |
| [`cross_check.py`](./cross_check.py) | `CrossCheckFilter`, agreement between the two directions |
| [`cross_check_method.py`](./cross_check_method.py) | `CrossCheckMethod`, whether the reverse pass agrees as the nearest neighbour or also by the ratio test |
| [`backend.py`](./backend.py) | `MatchBackend`, the three search strategies |
| [`flann_parameter.py`](./flann_parameter.py) | `FlannParameters`, index and search settings for FLANN |
| [`backends/`](./backends/README.md) | The nearest-descriptor search implementations |
| [`geometry/`](./geometry/README.md) | Robust geometric verification |

## Examples

```python
from image_keypoint import DescriptorKind, KeypointMatcher, MatchBackend, MatchingParameters

matcher = KeypointMatcher(
    parameters=MatchingParameters(
        descriptor_kind=DescriptorKind.FLOAT,
        backend=MatchBackend.FLANN,
        is_ratio_test_enabled=True,
        ratio_threshold=0.75,
        is_cross_check_enabled=True,
    )
)
pair = matcher.match(query_result, gallery_result)
pair.displacements  # (M, 2)
best = pair.top_by_distance(100)
```
