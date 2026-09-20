# backends

## Overview

Nearest-descriptor search. Each backend satisfies the `KnnSearch` protocol and returns a
`KnnMatchArray`, so `MatchingParameters.build_search` can pick one without the rest of
the pipeline noticing.

`BruteForceKnnSearch` is the default, and it drives `cv2.BFMatcher`. That was a
measurement rather than an assumption: OpenCV's brute-force kernel is vectorised and
threaded, and on a 3000-by-3000 SIFT problem it finishes in about half the time the
equivalent NumPy matrix product takes, even after its match objects are converted to
arrays. The conversion is done once, here, and never reaches the public API.

`NumpyKnnSearch` computes the same exact result entirely in NumPy. It earns its place on
three grounds: it slices the query block so peak memory is bounded by `block_size`
rather than by the problem size, it breaks distance ties deterministically, and it
exposes the distance matrix through `DistanceCalculator` for callers who want to do
something else with it.

## Components

| Component | Description |
| --------- | ----------- |
| [`search.py`](./search.py) | `KnnSearch`, the protocol all backends satisfy |
| [`brute_force.py`](./brute_force.py) | `BruteForceKnnSearch`, exact search through `cv2.BFMatcher` |
| [`numpy_brute_force.py`](./numpy_brute_force.py) | `NumpyKnnSearch`, exact search as a chunked matrix product |
| [`distance_calculator.py`](./distance_calculator.py) | `DistanceCalculator`, full distance matrices |
| [`flann.py`](./flann.py) | `FlannKnnSearch`, approximate search through FLANN |
| [`descriptor_converter.py`](./descriptor_converter.py) | `DescriptorConverter`, the dtype each metric's matcher needs |
| [`match_converter.py`](./match_converter.py) | `Cv2MatchConverter`, the one-shot conversion out of `cv2.DMatch` |

## Examples

### Distances as matrix products

Both metrics are rewritten so the pairwise term is a single matrix product, which hands
the work to BLAS:

- Euclidean uses `|a - b|^2 = |a|^2 + |b|^2 - 2 a . b`.
- Hamming uses `popcount(a XOR b) = popcount(a) + popcount(b) - 2 popcount(a AND b)`,
  unpacking the bits so that `popcount(a AND b)` is itself a matrix product.

The Hamming path is bit-exact against a reference implementation; the Euclidean path
accumulates in `float32`, which agrees with a `float64` reference to about one part in a
million on 128-dimensional SIFT descriptors.

```python
from image_keypoint import DistanceCalculator, DistanceMetric

distances = DistanceCalculator(metric=DistanceMetric.L2).compute(query, gallery)
distances.shape  # (M, N)
```

Note that this materialises the whole matrix. `NumpyKnnSearch` uses it one query slice
at a time for exactly that reason.

### Complete rows only

A backend that cannot return `k` neighbours for a query drops that row instead of
padding it. That keeps every `KnnMatchArray` row complete, which is what lets
`apply_ratio_test` rely on column `1` existing rather than checking for a sentinel.
