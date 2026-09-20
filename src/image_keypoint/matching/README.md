# matching

## Overview

Descriptor matching from raw descriptors through to a geometrically verified match set.
Matches are index arrays throughout — `MatchArray` holds three columns, `KnnMatchArray`
holds the `k` neighbours in columns — so every filter is an array expression.

That layout is what makes the two expensive filters cheap. Lowe's ratio test becomes one
comparison between two columns instead of a loop over nested match lists, and
cross-checking becomes two sorts instead of a pairwise scan: `MatchArray.mutual_best`
returns the same matches as OpenCVKeypoint's `filter_suboptimal_pair` about a hundred
times faster on a 14000-match set.

## Components

| Component | Description |
| --------- | ----------- |
| [`matcher.py`](./matcher.py) | `KeypointMatcher`, the search-and-filter pipeline |
| [`parameter.py`](./parameter.py) | `MatchingParameters`, the full configuration of a run |
| [`match_array.py`](./match_array.py) | `MatchArray`, one-to-one matches as index columns |
| [`knn_match_array.py`](./knn_match_array.py) | `KnnMatchArray`, the `k` neighbours per query, and the ratio test |
| [`matched_pair.py`](./matched_pair.py) | `MatchedPair`, two detection results plus the matches between them |
| [`backend.py`](./backend.py) | `MatchBackend`, the three search strategies |
| [`flann_parameter.py`](./flann_parameter.py) | `FlannParameters`, index and search settings for FLANN |
| [`backends/`](./backends/README.md) | The nearest-descriptor search implementations |
| [`geometry/`](./geometry/README.md) | Robust geometric verification |

## Examples

### The pipeline

```python
from image_keypoint import DescriptorKind, KeypointMatcher, MatchingParameters

matcher = KeypointMatcher(
    parameters=MatchingParameters(
        descriptor_kind=DescriptorKind.FLOAT,
        neighbor_count=2,
        is_ratio_test_enabled=True,
        ratio_threshold=0.75,
        is_mutual_best_enabled=True,
    )
)
pair = matcher.match(query_result, gallery_result)
```

The stages run in a fixed order: retrieve `k` neighbours, reduce to one match per query
with the ratio test or the nearest neighbour, keep only mutually closest matches, drop
matches beyond `max_distance`, sort by distance.

The descriptor kind is stated once and the metric, the dtype descriptors are cast to,
and the FLANN index type all follow from it. `KeypointMatcher.match` checks that both
detection results actually hold descriptors of that kind, so a mismatch is an error
rather than a silently wrong distance.

### Choosing the neighbour distances yourself

```python
neighbors = matcher.search_neighbors(query_result.descriptors, gallery_result.descriptors)
ratios = neighbors.distances[:, 0] / neighbors.distances[:, 1]
threshold = float(np.quantile(ratios, 0.3))
matches = neighbors.apply_ratio_test(threshold)
```

### Working with a matched pair

```python
pair.query_coordinates  # (M, 2), gathered by index
pair.gallery_coordinates  # (M, 2)
pair.displacements  # (M, 2)
pair.median_displacement  # (2,), resistant to outliers
pair.matches.distances  # (M,)
pair.query_descriptors  # (M, D)

best = pair.top_by_distance(100)
inliers = pair.filter_outliers()
```

`MatchedPair` keeps both detection results whole and only ever narrows the match set, so
the indices stay meaningful and a filtered pair can still be compared against the
unfiltered one.

### Backends

```python
from image_keypoint import MatchBackend

MatchBackend.BRUTE_FORCE  # cv2.BFMatcher; exact, the default, the fastest here
MatchBackend.NUMPY  # exact, bounded memory, deterministic ties
MatchBackend.FLANN  # approximate, for large galleries
```

All three return index and distance arrays. `BRUTE_FORCE` and `NUMPY` agree exactly
except where distances tie.
