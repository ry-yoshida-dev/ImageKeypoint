# visualization

## Overview

Drawing helpers for the three result types. They are built on OpenCV's drawing
primitives rather than on `cv2.drawKeypoints` and `cv2.drawMatches`, because those take
`cv2.KeyPoint` and `cv2.DMatch` objects and this package does not expose either. Drawing
from the arrays directly also gives more control than the OpenCV flag word does.

Every drawer returns a new three-channel image and leaves its input untouched.

## Components

| Component | Description |
| --------- | ----------- |
| [`keypoint_drawer.py`](./keypoint_drawer.py) | `KeypointDrawer`, circles sized and oriented from the keypoint columns |
| [`match_drawer.py`](./match_drawer.py) | `MatchDrawer`, a side-by-side canvas with connecting lines |
| [`dense_flow_drawer.py`](./dense_flow_drawer.py) | `DenseFlowDrawer`, the flow colour wheel |
| [`sparse_flow_drawer.py`](./sparse_flow_drawer.py) | `SparseFlowDrawer`, arrows for tracks and markers for losses |
| [`layout.py`](./layout.py) | `SideBySideLayout`, horizontal or vertical composition |

## Examples

### Keypoints

Radius and orientation come from the keypoint columns when the detector measured them
and fall back to a fixed radius and no orientation line when it did not, so a corner
detector and a scale-aware feature detector both draw sensibly without a caller checking
which is which.

```python
from image_keypoint import KeypointDrawer

canvas = KeypointDrawer(color=(0, 255, 0), fallback_radius=3).draw(image, result.keypoints)
```

### Matches

```python
from image_keypoint import MatchDrawer, SideBySideLayout

canvas = MatchDrawer(
    layout=SideBySideLayout.HORIZONTAL,
    max_matches=100,
).draw(query_image, gallery_image, pair)
```

`max_matches` keeps the closest matches, which is usually what makes a dense match set
readable.

### Flow

```python
from image_keypoint import DenseFlowDrawer, SparseFlowDrawer

cv2.imwrite("dense.png", DenseFlowDrawer().draw(dense_result))
cv2.imwrite("sparse.png", SparseFlowDrawer(magnification=3.0).draw(first, sparse_result))
```

`DenseFlowDrawer` maps direction to hue and length to brightness. Leave `max_magnitude`
unset and each frame scales against its own maximum; set it to keep brightness
comparable across a sequence. `SparseFlowDrawer` marks the keypoints the tracker lost
alongside the arrows, so a frame shows both what moved and what was dropped.
