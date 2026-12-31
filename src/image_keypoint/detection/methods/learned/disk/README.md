# disk

## Overview

DISK ([Tyszkiewicz et al., 2020](https://arxiv.org/abs/2006.13566)). One U-Net predicts a score
and a descriptor for every pixel; keypoints are peaks of the score and lie on whole pixels of
the network input.

## Components

| Component | Description |
| --------- | ----------- |
| [`detector.py`](./detector.py) | `DiskDetector` |
| [`parameter.py`](./parameter.py) | `DiskParameters` |
| [`model.py`](./model.py) | `DiskModel`, trained with depth or with epipolar geometry only |
| [`weights.py`](./weights.py) | Where each file is published |
| [`network/`](./network/README.md) | The network itself |
