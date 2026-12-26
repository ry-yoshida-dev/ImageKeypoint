# corner_response

## Overview

Detectors that score every pixel and then extract corners from the response map, so
each corner keeps its score and `max_keypoints` ranks by it. The shared base classes
threshold the map relative to its strongest value and suppress non-maxima.

## Components

| Component | Description |
| --------- | ----------- |
| [`parameter.py`](./parameter.py) | `CornerResponseParameters`, thresholding and suppression settings |
| [`detector.py`](./detector.py) | `CornerResponseDetector`, turning a response map into keypoints |
| [`harris/`](./harris/README.md) | `HarrisParameters` and `HarrisDetector` |
| [`shi_tomasi/`](./shi_tomasi/README.md) | `ShiTomasiParameters` and `ShiTomasiDetector` |
