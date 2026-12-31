# methods

## Overview

One parameter class per `DetectionMethod`, grouped by how the method finds keypoints.
Each class validates its settings on construction, registers itself for its method, and
builds the detector it configures. The enumerations beside a class are the OpenCV
options that method accepts. Presets in [config/detection/](../../config/README.md)
mirror these groups.

## Components

| Component | Description |
| --------- | ----------- |
| [`scale_invariant/`](./scale_invariant/README.md) | SIFT, KAZE, AKAZE, ORB and BRISK, which detect across scales and compute descriptors |
| [`segment_test/`](./segment_test/README.md) | FAST and AGAST, corners found by a segment test on a pixel ring |
| [`region/`](./region/README.md) | MSER and SimpleBlob, centres of stable regions and blobs |
| [`corner_response/`](./corner_response/README.md) | Harris and Shi-Tomasi, corners extracted from a dense response map |
| [`learned/`](./learned/README.md) | ALIKED, DISK and DaD, neural networks from the `learned` extra |
