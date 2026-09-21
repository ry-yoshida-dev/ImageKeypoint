# tests

## Overview

The suite checks contracts rather than implementations: the invariants each container
promises, the errors each parameter class rejects, and — where a ground truth exists —
that the algorithms recover it.

Where a setting is meant to reach OpenCV, the test moves it and asserts the result
changes, because a parameter that never arrives fails silently rather than loudly. The
same applies to cross-checking, which is asserted against
`cv2.BFMatcher(..., crossCheck=True)` directly.

The fixtures build a known geometry. `textured_image` is blurred noise that every
detector finds keypoints in, `warped_image` is that image through a known homography,
and `shifted_image` is it translated by a known integer offset. So the matching tests
can assert that recovered correspondences reproject to within two pixels of the truth,
and the flow tests can assert that the recovered displacement is the one applied, at
every scale factor and for both trackers.

## Components

| Component | Description |
| --------- | ----------- |
| [`conftest.py`](./conftest.py) | Fixture images with a known homography and a known translation |
| [`test_keypoint_array.py`](./test_keypoint_array.py) | `KeypointArray` invariants, selection, scaling and masking |
| [`test_detection.py`](./test_detection.py) | Every detection method, that its settings reach the backend, masking, scaling, validation and the immutability of parameters and results |
| [`test_matching.py`](./test_matching.py) | Distance exactness, backend agreement, the filters against OpenCV, and geometric recovery |
| [`test_flow.py`](./test_flow.py) | Dense and sparse flow against the known translation, and the channel layout each tracker receives |
| [`test_visualization.py`](./test_visualization.py) | Canvas shapes and that the drawers mark the image |

## Examples

```bash
pytest
pytest tests/test_matching.py -k homography
pytest -q
```

Four skips are expected: they are the descriptor-alignment checks for FAST, AGAST, MSER
and SimpleBlob, which produce keypoints only and so have no descriptor block to align.
