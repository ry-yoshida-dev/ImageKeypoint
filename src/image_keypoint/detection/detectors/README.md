# detectors

## Overview

Detector implementations. `Feature2DDetector` covers the nine methods OpenCV drives
through `cv2.Feature2D`; Harris and Shi-Tomasi share `CornerResponseDetector`, which
extracts corners from a dense response map so each corner keeps its score.

## Components

| Component | Description |
| --------- | ----------- |
| [`feature2d.py`](./feature2d.py) | `Feature2DDetector`, for the nine `cv2.Feature2D` methods |
| [`corner_response.py`](./corner_response.py) | `CornerResponseDetector`, thresholding and suppressing a response map |
| [`harris.py`](./harris.py) | `HarrisDetector`, over the `cv2.cornerHarris` response |
| [`shi_tomasi.py`](./shi_tomasi.py) | `ShiTomasiDetector`, over the `cv2.cornerMinEigenVal` response |
| [`feature2d_output.py`](./feature2d_output.py) | `Feature2DOutput`, one `cv2.Feature2D` call's keypoints and descriptors |
| [`keypoint_converter.py`](./keypoint_converter.py) | `Cv2KeypointConverter`, the one-shot conversion out of `cv2.KeyPoint` |
