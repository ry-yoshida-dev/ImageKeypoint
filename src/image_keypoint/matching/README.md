# matching

## Overview

Descriptor matching from raw descriptors through to a geometrically verified match set.
Matches are index arrays throughout — `MatchArray` holds three columns, `KnnMatchArray`
holds the `k` neighbours in columns — so every filter is an array expression.

That layout is what makes Lowe's ratio test cheap: one comparison between two columns
instead of a loop over nested match lists. The same layout makes `unique_by_query` and
`unique_by_gallery` a single `lexsort` rather than a pairwise scan.

Cross-checking is deliberately not one of those. Whether a gallery descriptor prefers
this query over every other one cannot be read off the forward matches at any cost,
because the query it really prefers may not be among them — the ratio test may have
removed it, or the forward pass may never have matched it. `CrossCheckFilter` therefore
runs the gallery-to-query direction and returns exactly what
`cv2.BFMatcher(..., crossCheck=True)` does.

## Components

| Component | Description |
| --------- | ----------- |
| [`matcher.py`](./matcher.py) | `KeypointMatcher`, the search-and-filter pipeline |
| [`parameter.py`](./parameter.py) | `MatchingParameters`, the full configuration of a run |
| [`match_array.py`](./match_array.py) | `MatchArray`, one-to-one matches as index columns |
| [`knn_match_array.py`](./knn_match_array.py) | `KnnMatchArray`, the `k` neighbours per query, and the ratio test |
| [`matched_pair.py`](./matched_pair.py) | `MatchedPair`, two detection results plus the matches between them |
| [`cross_check.py`](./cross_check.py) | `CrossCheckFilter`, agreement between the two directions |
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
        is_cross_check_enabled=True,
    )
)
pair = matcher.match(query_result, gallery_result)
```

The stages run in a fixed order: retrieve the neighbours, reduce to one match per query
with the ratio test or the nearest neighbour, cross-check against a gallery-to-query
pass, drop matches beyond `max_distance`, sort by distance. Cross-checking costs a
second search, so it is off by default.

`MatchingParameters` is frozen. `KeypointMatcher` builds its search backend once and
reads the filter settings on every call, so a configuration that could be edited
afterwards would have some edits take effect and others silently not; build a new
matcher, or a `dataclasses.replace` of the parameters, instead.

Only the neighbours a stage reads are retrieved. With the ratio test off the pipeline
runs a one-neighbour search rather than retrieving `neighbor_count` of them and keeping
the nearest; `MatchingParameters.required_neighbor_count` states the depth it will use.
`search_neighbors` always retrieves the full configured `neighbor_count`, which is what
makes it the way to inspect the neighbour distribution.

The descriptor kind is stated once and the metric, the dtype descriptors are cast to,
and the FLANN index type all follow from it. `KeypointMatcher.match` checks that both
detection results actually hold descriptors of that kind, so a mismatch is an error
rather than a silently wrong distance. A detection result that found nothing is not a
mismatch: it carries no descriptor block to disagree about, so the pair comes back with
an empty match set instead of an error.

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
unfiltered one. The gather behind `query_coordinates` and `gallery_coordinates` is
cached, so reading the displacements, their median and a geometric fit gathers once
rather than three times.

### Backends

```python
from image_keypoint import MatchBackend

MatchBackend.BRUTE_FORCE  # cv2.BFMatcher; exact, the default, the fastest here
MatchBackend.NUMPY  # exact, bounded memory, deterministic ties
MatchBackend.FLANN  # approximate, for large galleries
```

All three return index and distance arrays. `BRUTE_FORCE` and `NUMPY` agree exactly
except where distances tie.
