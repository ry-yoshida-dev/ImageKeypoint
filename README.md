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
  the `k` neighbours in columns, which turns Lowe's ratio test into one comparison
  between two columns and one-per-query filtering into a single `lexsort`.
- **Every setting reaches the backend.** Each method has its own parameter class, and
  that class builds the OpenCV detector. `OrbParameters(feature_count=4000)` gives 4000
  features, not ORB's default 500.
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
| Keep one match per query | An `O(n^2)` pairwise scan | One `lexsort`, `O(n log n)` |

Detection and the nearest-neighbour search are OpenCV kernels in both libraries, so an
end-to-end detect-and-match pass does the same work; what changes is everything a caller
does with the results afterwards.

Cross-checking is the one place where the honest answer is that no layout makes it
cheap. Whether a gallery descriptor prefers this query over every other one cannot be
read off the forward matches, because the query it really prefers may not be among them.
`CrossCheckFilter` runs the gallery-to-query direction and returns exactly what
`cv2.BFMatcher(..., crossCheck=True)` does; it is off by default because it costs a
second search.

Correctness differences worth naming:

- **BRISK, KAZE, AKAZE and AGAST work on OpenCV 5.** OpenCV 5.0 moved their factories
  into `cv2.xfeatures2d`. OpenCVKeypoint calls `cv2.BRISK_create` and fails; this
  library looks in both namespaces.
- **Masks are honoured by every method.** The mask is re-applied at the input
  resolution after coordinates are mapped back, so the detectors whose OpenCV backend
  ignores the mask argument no longer silently return keypoints outside it.
- **`RobustEstimator.MAGSAC` really is MAGSAC.** `cv2.MAGSAC` shares its value with
  `cv2.FM_8POINT`, so passing it to a fundamental matrix estimate selects the plain
  eight-point solver instead. This library uses `cv2.USAC_MAGSAC` for both models.
- **Detector settings are not silently dropped.** OpenCVKeypoint builds every
  `cv2.Feature2D` detector from its factory's defaults, so ORB returns at most 500
  keypoints whatever it is asked for. Here each method has a parameter class whose
  values reach the factory call.
- **Shi-Tomasi corners carry their score.** `cv2.goodFeaturesToTrack` ranks corners by
  the minimum eigenvalue but never reports it, which leaves `responses` empty and
  `max_keypoints` with nothing to rank by. This library reads `cv2.cornerMinEigenVal`
  and extracts the corners itself, so the score survives.
- **RLOF receives colour.** RLOF models illumination change from colour. Reducing a
  frame to grayscale and expanding it back to three channels, as OpenCVKeypoint does,
  hands it three identical channels and defeats the point of selecting it.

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
    GeometricModel,
    KeypointMatcher,
    MatchingParameters,
    SiftParameters,
)

query_image = cv2.imread("query.png", cv2.IMREAD_GRAYSCALE)
gallery_image = cv2.imread("gallery.png", cv2.IMREAD_GRAYSCALE)

detector = SiftParameters(feature_count=4000).build_detector()
query = detector.detect(query_image)
gallery = detector.detect(gallery_image)

matcher = KeypointMatcher(
    parameters=MatchingParameters(descriptor_kind=DetectionMethod.SIFT.descriptor_kind)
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
already known — the previous frame's tracked positions, for instance. Selecting
`SparseFlowAlgorithm.RLOF` and passing colour frames gets colour tracking; RLOF has
nothing to gain from a grayscale pair.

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

Each method has its own parameter class, reachable from the method itself through
`DetectionMethod.parameter_class`.

| Method | Type | Descriptor | Parameter class |
| ------ | ---- | ---------- | --------------- |
| `SIFT` | Feature | float | `SiftParameters` |
| `KAZE` | Feature | float | `KazeParameters` |
| `ORB` | Feature | binary | `OrbParameters` |
| `BRISK` | Feature | binary | `BriskParameters` |
| `AKAZE` | Feature | binary (MLDB) or float | `AkazeParameters` |
| `FAST` | Corner | — | `FastParameters` |
| `AGAST` | Corner | — | `AgastParameters` |
| `MSER` | Region | — | `MserParameters` |
| `SIMPLE_BLOB` | Blob | — | `SimpleBlobParameters` |
| `HARRIS` | Corner | — | `HarrisParameters` |
| `SHI_TOMASI` | Corner | — | `ShiTomasiParameters` |

`Feature2DParameters.is_brief_applied` describes a method's keypoints with BRIEF, which
makes `FAST`, `AGAST`, `MSER` and `SIMPLE_BLOB` matchable. `ORB` and `BRISK` accept it
too, replacing the binary descriptor they compute themselves; the float-descriptor
methods do not, since their descriptors are the reason to select them. BRISK,
KAZE, AKAZE, AGAST and BRIEF live in `cv2.xfeatures2d` on OpenCV 5, so they need a
build that ships the `opencv_contrib` `xfeatures2d` module; a build without it raises a
message naming the missing factory rather than failing at import.

`max_keypoints` trims what this package returns, and orders the result by descending
response whether or not the cap binds. Where a method has a budget of its own —
`SiftParameters.feature_count`, `OrbParameters.feature_count` — set that instead, so the
detector does less work rather than more.

```python
from image_keypoint import AkazeParameters, DetectionMethod, OrbParameters

OrbParameters(feature_count=4000, fast_threshold=12).build_detector()
AkazeParameters(threshold=0.0005, octave_count=5).build_detector()
DetectionMethod.BRISK.parameter_class(threshold=20).build_detector()
```

## Development

```bash
pytest
mypy --strict src/image_keypoint
ruff check src tests
ruff format src tests
```

The package passes `mypy --strict` with no suppressions. `Any` does not appear in any
annotation, and the `cast` calls that remain all sit on a lookup against an OpenCV
module, where the relationship cannot be expressed statically.
