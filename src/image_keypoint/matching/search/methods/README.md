# methods

## Overview

One folder per `SearchMethod`, holding the method's parameters and the search they
build. Presets in [config/matching/search/](../../../config/README.md) mirror them.

## Components

| Component | Description |
| --------- | ----------- |
| [`brute_force/`](./brute_force/README.md) | Exact search through `cv2.BFMatcher`, the default |
| [`numpy/`](./numpy/README.md) | Exact search as a block-wise matrix product, with bounded memory and deterministic ties |
| [`flann/`](./flann/README.md) | Approximate search through `cv2.FlannBasedMatcher` |
