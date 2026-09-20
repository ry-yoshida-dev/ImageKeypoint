# ImageKeypoint

## Overview

ImageKeypoint performs keypoint detection, descriptor matching and optical flow on an
OpenCV backend, and presents every result as NumPy arrays.

It is a rewrite of [OpenCVKeypoint](https://github.com/ry-yoshida-dev/OpenCVKeypoint).
That library returned OpenCV's own containers — sequences of `cv2.KeyPoint`, nested
lists of `cv2.DMatch` — which meant that reading a coordinate cost a Python attribute
access per keypoint, that filtering meant a loop, and that callers had to branch on
which of two result types a detector happened to return. Here the data layout is the
design:

- **Columns, not objects.** `KeypointArray` stores positions, sizes, angles, responses,
  octaves and class ids as six parallel arrays. Attribute access is a view. OpenCV's
  keypoints are converted once, at detection time, and never again.
- **One result type per stage.** `DetectionResult` covers every detector. Columns a
  detector cannot measure are `nan`, not a `-1` sentinel that arithmetic would swallow.
- **Matches as index arrays.** `MatchArray` holds three columns; `KnnMatchArray` holds
  the `k` neighbours in columns, which turns Lowe's ratio test into one comparison and
  cross-checking into two sorts instead of a pairwise scan.
- **Immutable results.** Every transformation returns a new object. Nothing is scaled,
  filtered or sorted in place behind the caller's back.
- **`cv2` stays inside.** No `cv2.KeyPoint` or `cv2.DMatch` appears in the public API,
  including in the drawing helpers.

### What that changes in practice

The work a caller does with a result changes shape, not just constant factor:

| Operation | OpenCVKeypoint | ImageKeypoint |
| --------- | -------------- | ------------- |
| Read all keypoint coordinates | One Python attribute access per keypoint | A view on an existing array |
| Gather matched coordinates | A Python loop over `cv2.DMatch` | One indexing expression |
| Lowe's ratio test | A loop over nested match lists | One comparison between two columns |
| Cross-check filtering | An `O(n^2)` pairwise scan | Two sorts, `O(n log n)` |

Cross-checking is the largest single change: `MatchArray.mutual_best` returns the same
matches as the pairwise scan it replaces. Detection and the nearest-neighbour search are
OpenCV kernels in both libraries, so an end-to-end detect-and-match pass does the same
work; what changes is everything a caller does with the results afterwards.

Three correctness differences are worth naming:

- **BRISK, KAZE, AKAZE and AGAST work on OpenCV 5.** OpenCV 5.0 moved their factories
  into `cv2.xfeatures2d`. OpenCVKeypoint calls `cv2.BRISK_create` and fails; this
  library looks in both namespaces.
- **Masks are honoured by every method.** The mask is re-applied at the input
  resolution after coordinates are mapped back, so the detectors whose OpenCV backend
  ignores the mask argument no longer silently return keypoints outside it.
- **`RobustEstimator.MAGSAC` really is MAGSAC.** `cv2.MAGSAC` shares its value with
  `cv2.FM_8POINT`, so passing it to a fundamental matrix estimate selects the plain
  eight-point solver instead. This library uses `cv2.USAC_MAGSAC` for both models.

For package-level detail see [`src/image_keypoint/README.md`](src/image_keypoint/README.md).

## Installation

Python 3.12 or newer.

```bash
pip install .
```

For development, including pytest, mypy and ruff:

```bash
pip install -e ".[dev]"
```

The only runtime dependencies are `numpy` and `opencv-contrib-python`.

## Examples

### Detect and match

```python
import cv2

from image_keypoint import (
    DetectionMethod,
    DetectionParameters,
    GeometricModel,
    KeypointMatcher,
    MatchingParameters,
)

query_image = cv2.imread("query.png", cv2.IMREAD_GRAYSCALE)
gallery_image = cv2.imread("gallery.png", cv2.IMREAD_GRAYSCALE)

method = DetectionMethod.SIFT
detector = DetectionParameters(method=method, max_keypoints=4000).build_detector()
query = detector.detect(query_image)
gallery = detector.detect(gallery_image)

matcher = KeypointMatcher(
    parameters=MatchingParameters(descriptor_kind=method.descriptor_kind)
)
pair = matcher.match(query, gallery)
inliers = pair.filter_outliers(model=GeometricModel.HOMOGRAPHY)

print(f"{len(inliers)} of {len(pair)} matches are geometric inliers")
print(f"median displacement: {inliers.median_displacement}")
```

Everything after `detect` is array work. `pair.query_coordinates` is an `(M, 2)` block
gathered by index, `pair.displacements` is its difference with the gallery side, and
`inliers.matches.distances` is a plain `(M,)` float column.

### Keep the homography, not just the inliers

`filter_outliers` throws the fitted model away. When it is wanted — to warp one image
onto the other, say — ask for the estimate itself:

```python
estimation = pair.estimate_geometry(model=GeometricModel.HOMOGRAPHY)
print(f"inlier ratio: {estimation.inlier_ratio:.2f}")

aligned = cv2.warpPerspective(
    query_image,
    estimation.matrix,
    (gallery_image.shape[1], gallery_image.shape[0]),
)
verified = pair.select(estimation.is_inlier)
```

### Restrict detection to a region

The mask is given in input-image coordinates and works for every method, whatever its
OpenCV backend does with it.

```python
import numpy as np

mask = np.zeros(query_image.shape[:2], dtype=np.uint8)
mask[100:400, 200:600] = 1

result = detector.detect(query_image, mask)
assert bool(np.all(result.keypoints.within_mask(mask)))
```

### Optical flow

```python
from image_keypoint import (
    FarnebackFlow,
    FarnebackParameters,
    SparseFlow,
    SparseFlowParameters,
)

source_frame = cv2.imread("frame0.png", cv2.IMREAD_GRAYSCALE)
target_frame = cv2.imread("frame1.png", cv2.IMREAD_GRAYSCALE)

dense = FarnebackFlow(parameters=FarnebackParameters(scale_factor=0.5)).run(
    source_frame, target_frame
)
print(f"mean displacement: {dense.mean_displacement}")
print(f"flow at two points: {dense.sample(np.array([[10.5, 20.5], [80.0, 90.0]], np.float32))}")

sparse = SparseFlow(parameters=SparseFlowParameters()).run(source_frame, target_frame)
print(f"tracked {sparse.tracked_count} of {sparse.count}")
print(f"median displacement: {sparse.median_displacement}")
```

`SparseFlow` seeds itself with Shi-Tomasi corners by default, accepts any detector in
its place, and accepts `source_coordinates` directly when the points to track are
already known — the previous frame's tracked positions, for instance.

### Draw the results

```python
from image_keypoint import DenseFlowDrawer, KeypointDrawer, MatchDrawer

cv2.imwrite("keypoints.png", KeypointDrawer().draw(query_image, query.keypoints))
cv2.imwrite("matches.png", MatchDrawer(max_matches=100).draw(query_image, gallery_image, inliers))
cv2.imwrite("flow.png", DenseFlowDrawer().draw(dense))
```

### Save and reload keypoints

`KeypointArray` packs into one structured array, so `np.save` round-trips it without a
serialisation format of its own.

```python
np.save("keypoints.npy", query.keypoints.to_structured_array())

from image_keypoint import KeypointArray

restored = KeypointArray.from_structured_array(np.load("keypoints.npy"))
```

## Supported detectors

| Method | Type | Descriptor | Parameter class |
| ------ | ---- | ---------- | --------------- |
| `SIFT` | Feature | float | `DetectionParameters` |
| `KAZE` | Feature | float | `DetectionParameters` |
| `ORB` | Feature | binary | `DetectionParameters` |
| `BRISK` | Feature | binary | `DetectionParameters` |
| `AKAZE` | Feature | binary (MLDB) | `DetectionParameters` |
| `FAST` | Corner | — | `DetectionParameters` |
| `AGAST` | Corner | — | `DetectionParameters` |
| `MSER` | Region | — | `DetectionParameters` |
| `SIMPLE_BLOB` | Blob | — | `DetectionParameters` |
| `HARRIS` | Corner | — | `HarrisParameters` |
| `SHI_TOMASI` | Corner | — | `ShiTomasiParameters` |

`DetectionParameters.is_brief_applied` attaches BRIEF descriptors to the methods that
produce none, which makes `FAST`, `AGAST`, `MSER` and `SIMPLE_BLOB` matchable. BRISK,
KAZE, AKAZE, AGAST and BRIEF live in `cv2.xfeatures2d` on OpenCV 5, so they need a
build that ships the `opencv_contrib` `xfeatures2d` module; a build without it raises a
message naming the missing factory rather than failing at import.

## Development

```bash
pytest
mypy --strict src/image_keypoint
ruff check src tests
ruff format src tests
```

The package passes `mypy --strict` with no suppressions. `Any` does not appear in any
annotation, and the two `cast` calls that remain both sit on a `getattr` against an
OpenCV module, where the relationship cannot be expressed statically.
