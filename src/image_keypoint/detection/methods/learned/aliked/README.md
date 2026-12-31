# aliked

## Overview

ALIKED ([Zhao et al., 2023](https://arxiv.org/abs/2304.03608)). A keypoint is a peak of the score
map, moved between pixels by the scores around it. Its descriptor is sampled at positions the
network chooses per keypoint.

## Components

| Component | Description |
| --------- | ----------- |
| [`detector.py`](./detector.py) | `AlikedDetector` |
| [`parameter.py`](./parameter.py) | `AlikedParameters`, among them the score a keypoint must reach |
| [`model.py`](./model.py) | `AlikedModel`, the published sizes; the name gives the number of sampling positions |
| [`weights.py`](./weights.py) | Where each file is published |
| [`network/`](./network/README.md) | The network itself |
