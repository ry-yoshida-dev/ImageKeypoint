# flow

## Overview

Dense and sparse optical flow. Both compute on a scaled working pair and return results
in input-frame coordinates, sharing validation and scaling through `FlowProcessor`.

## Components

| Component | Description |
| --------- | ----------- |
| [`processor.py`](./processor.py) | `FlowProcessor`, the base class owning validation and scaling |
| [`prepared_frames.py`](./prepared_frames.py) | `PreparedFrames`, a validated pair at the working resolution |
| [`parameter.py`](./parameter.py) | `FlowParameters`, the settings both halves share |
| [`dense/`](./dense/README.md) | Farneback dense flow |
| [`sparse/`](./sparse/README.md) | Lucas-Kanade and RLOF sparse tracking |
