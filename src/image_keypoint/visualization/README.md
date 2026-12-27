# visualization

## Overview

Drawing helpers for keypoints, matches and flow, built on OpenCV's drawing primitives
from the result arrays. Each drawer is a frozen settings class buildable from a config
section; it returns a new three-channel image and leaves its input untouched.

## Components

| Component | Description |
| --------- | ----------- |
| [`keypoint_drawer.py`](./keypoint_drawer.py) | `KeypointDrawer`, circles sized and oriented from the keypoint columns |
| [`match_drawer.py`](./match_drawer.py) | `MatchDrawer`, a side-by-side canvas with connecting lines |
| [`dense_flow_drawer.py`](./dense_flow_drawer.py) | `DenseFlowDrawer`, the flow colour wheel |
| [`sparse_flow_drawer.py`](./sparse_flow_drawer.py) | `SparseFlowDrawer`, arrows for tracks and markers for losses |
| [`layout.py`](./layout.py) | `SideBySideLayout`, horizontal or vertical composition |
| [`color.py`](./color.py) | `Color`, an 8-bit colour named by its channels |

## Examples

```python
from image_keypoint import Color, DenseFlowDrawer, KeypointDrawer, MatchDrawer, SideBySideLayout

keypoints = KeypointDrawer(color=Color(red=0, green=255, blue=0)).draw(image, result.keypoints)
matches = MatchDrawer(layout=SideBySideLayout.VERTICAL, max_matches=100).draw(
    query_image, gallery_image, matched
)
flow = DenseFlowDrawer().draw(dense_result)
```
