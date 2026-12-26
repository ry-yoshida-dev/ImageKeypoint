# scale_invariant

## Overview

The methods that detect keypoints across scales, estimate an orientation and compute
their own descriptors: float descriptors for SIFT and KAZE, binary ones for ORB and
BRISK, and either for AKAZE.

## Components

| Component | Description |
| --------- | ----------- |
| [`sift/`](./sift/README.md) | `SiftParameters` and `SiftDescriptorNormalization` |
| [`kaze/`](./kaze/README.md) | `KazeParameters` and `Diffusivity` |
| [`akaze/`](./akaze/README.md) | `AkazeParameters` and `AkazeDescriptorType` |
| [`orb/`](./orb/README.md) | `OrbParameters` and `OrbScoreType` |
| [`brisk/`](./brisk/README.md) | `BriskParameters` |
