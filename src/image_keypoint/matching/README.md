# matching

## Overview

Descriptor matching from raw descriptors to a geometrically verified match set.
`KeypointMatcher` retrieves neighbours, applies the ratio test or nearest neighbour,
optional cross-checking and a distance bound, and returns a `MatchedDetections`. Matches are
index arrays throughout, so every filter is an array expression.

## Components

| Component | Description |
| --------- | ----------- |
| [`matcher.py`](./matcher.py) | `KeypointMatcher`, the search-and-filter pipeline |
| [`protocol.py`](./protocol.py) | `DetectionMatcher`, the structural type that `KeypointMatcher` and the learned matchers share |
| [`parameter.py`](./parameter.py) | `MatchingParameters`, the full configuration of a run |
| [`match_array.py`](./match_array.py) | `MatchArray`, one-to-one matches as index columns |
| [`knn_match_array.py`](./knn_match_array.py) | `KnnMatchArray`, the `k` neighbours per query, and the ratio test |
| [`matched_detections.py`](./matched_detections.py) | `MatchedDetections`, two detection results plus the matches between them |
| [`cross_check.py`](./cross_check.py) | `CrossCheckFilter`, agreement between the two directions |
| [`cross_check_method.py`](./cross_check_method.py) | `CrossCheckMethod`, whether the reverse pass agrees as the nearest neighbour or also by the ratio test |
| [`search/`](./search/README.md) | Nearest-descriptor search methods and their parameters |
| [`geometry/`](./geometry/README.md) | Robust geometric verification |
| [`learned/`](./learned/README.md) | LightGlue and LoMa, neural networks from the `learned` extra |

## Examples

```python
from image_keypoint import (
    DescriptorKind,
    KeypointMatcher,
    MatchingParameters,
    SearchMethod,
    SearchMethodConfig,
)

matcher = KeypointMatcher(
    parameters=MatchingParameters(
        descriptor_kind=DescriptorKind.FLOAT,
        search=SearchMethodConfig(SearchMethod.FLANN, {"checks": 100}),
        is_ratio_test_enabled=True,
        ratio_threshold=0.75,
        is_cross_check_enabled=True,
    )
)
matched = matcher.match(query_result, gallery_result)
matched.displacements  # (M, 2)
best = matched.top_by_distance(100)
```
