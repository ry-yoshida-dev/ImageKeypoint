# tests

## Overview

Contract tests for the package: container invariants, parameter validation, that settings
reach OpenCV, and recovery of a known geometry (a homography and a translation) by
matching and flow.

## Components

| Component | Description |
| --------- | ----------- |
| [`conftest.py`](./conftest.py) | Fixture images with a known homography and a known translation |
| [`test_keypoint_array.py`](./test_keypoint_array.py) | `KeypointArray` invariants, selection, scaling and masking |
| [`test_parameter_limits.py`](./test_parameter_limits.py) | The last accepted and the first rejected value of every bounded setting |
| [`test_detection.py`](./test_detection.py) | Every detection method, settings reaching the backend, masking, scaling and validation |
| [`test_matching.py`](./test_matching.py) | Distance exactness, backend agreement, filters against OpenCV, and geometric recovery |
| [`test_flow.py`](./test_flow.py) | Dense and sparse flow against the known translation |
| [`test_visualization.py`](./test_visualization.py) | Canvas shapes, that the drawers mark the image, and colours |
| [`test_config_presets.py`](./test_config_presets.py) | Every YAML preset builds, holds every parameter and equals the defaults |
| [`test_learned_import.py`](./test_learned_import.py) | The package without its `learned` extra |
| [`test_learned_detection.py`](./test_learned_detection.py) | Learned detectors with untrained networks, peaks, and coordinate mapping |
| [`test_learned_matching.py`](./test_learned_matching.py) | Learned matchers with untrained networks, rejected detections, and geometric recovery with real weights |
| [`test_learned_presets.py`](./test_learned_presets.py) | Presets of the learned matchers and of DaD with each descriptor |

## Examples

```bash
pytest tests/test_matching.py -k homography
pytest -m pretrained --run-pretrained  # downloads real weights
```

Without the `learned` extra, the learned tests are skipped. Four more skips are expected: the descriptor-alignment checks for FAST, AGAST, MSER and
SimpleBlob, which produce no descriptors. So are the pretrained tests without `--run-pretrained`.
