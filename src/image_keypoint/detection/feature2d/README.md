# feature2d

## Overview

The detector behind every method OpenCV drives through `cv2.Feature2D`: SIFT, KAZE,
AKAZE, ORB, BRISK, FAST, AGAST, MSER and SimpleBlob. The method's parameter class
supplies the factory arguments, and BRIEF descriptors can be attached to the methods
that allow it. OpenCV 5 moved several factories into `cv2.xfeatures2d`, so every lookup
spans both namespaces.

## Components

| Component | Description |
| --------- | ----------- |
| [`parameter.py`](./parameter.py) | `Feature2DParameters`, the abstract base of these methods' parameters, with the BRIEF options |
| [`detector.py`](./detector.py) | `Feature2DDetector`, running the OpenCV backend and BRIEF |
| [`factory.py`](./factory.py) | `Feature2DFactory`, instantiating OpenCV factories across builds |
| [`namespace.py`](./namespace.py) | `OpenCVNamespace`, attribute lookup spanning `cv2` and `cv2.xfeatures2d` |
| [`output.py`](./output.py) | `Feature2DOutput`, one `cv2.Feature2D` call's keypoints and descriptors |
| [`keypoint_converter.py`](./keypoint_converter.py) | `KeypointConverter`, the one-shot conversion out of `cv2.KeyPoint` |
