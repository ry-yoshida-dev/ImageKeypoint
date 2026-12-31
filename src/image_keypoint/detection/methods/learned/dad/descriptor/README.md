# descriptor

## Overview

DeDoDe ([Edstedt et al., 2023](https://arxiv.org/abs/2308.08479)) in the versions trained with LoMa.
It computes a dense map from the image at its own input size and reads it at the keypoints.

## Components

| Component | Description |
| --------- | ----------- |
| [`model.py`](./model.py) | `DedodeModel`, the published descriptors and their dimensions |
| [`describer.py`](./describer.py) | `DedodeDescriber`, loads a descriptor and applies it to keypoints |
| [`network.py`](./network.py) | `DedodeNetwork`, the dense descriptor map |
| [`vision_encoder.py`](./vision_encoder.py) | `VisionEncoder`, VGG for the fine scales and DINOv2 for the coarsest |
| [`vision_transformer.py`](./vision_transformer.py) | The DINOv2 vision transformer |
| [`transformer_block.py`](./transformer_block.py) | `TransformerBlock`, one of its layers |
