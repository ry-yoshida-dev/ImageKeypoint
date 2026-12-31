# loma

## Overview

LoMa ([Nordström et al., 2026](https://arxiv.org/abs/2604.04931)), attention matchers in several sizes for
[DaD keypoints with DeDoDe descriptors](../../../../detection/methods/learned/dad/README.md).
`loma_b64` and `loma_b128` go with the light descriptors. The others need a descriptor with a
DINOv2 ViT-L and a large GPU.

## Components

| Component | Description |
| --------- | ----------- |
| [`matcher.py`](./matcher.py) | `LomaMatcher` |
| [`parameter.py`](./parameter.py) | `LomaParameters` |
| [`model.py`](./model.py) | `LomaModel`, the published sizes and the descriptor of each |
| [`network.py`](./network.py) | `LomaNetwork`, a fixed number of attention layers and one assignment |
