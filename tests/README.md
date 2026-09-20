# tests

## Overview

The suite checks contracts rather than implementations: the invariants each container
promises, the errors each parameter class rejects, and — where a ground truth exists —
that the algorithms recover it.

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
| [`test_detection.py`](./test_detection.py) | Every detection method, masking, scaling and parameter validation |
| [`test_matching.py`](./test_matching.py) | Distance exactness, backend agreement, the filters and geometric recovery |
| [`test_flow.py`](./test_flow.py) | Dense and sparse flow against the known translation |
| [`test_visualization.py`](./test_visualization.py) | Canvas shapes and that the drawers mark the image |

## Examples

```bash
pytest
pytest tests/test_matching.py -k homography
pytest -q
```

Four skips are expected: they are the descriptor-kind checks for MSER and SimpleBlob,
which find no keypoints in the noise fixture and so have no descriptors to classify.
