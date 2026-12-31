# dad

## Overview

DaD ([Edstedt et al., 2025](https://arxiv.org/abs/2503.07347)), a detector without a descriptor.
Name a `descriptor` to match its keypoints with
[LoMa](../../../../matching/learned/methods/loma/README.md); the descriptor must be the one the
matcher was trained with, which `LomaModel.descriptor_model` gives.

The `g256` and `r256` descriptors contain a DINOv2 ViT-L. One image took about 8 GB of memory on
a CPU, so they are meant for a large GPU.

## Components

| Component | Description |
| --------- | ----------- |
| [`detector.py`](./detector.py) | `DadDetector` |
| [`parameter.py`](./parameter.py) | `DadParameters`, among them the descriptor and its input size |
| [`model.py`](./model.py) | `DadModel`, the general weights and those biased to light or dark keypoints |
| [`weights.py`](./weights.py) | Where each file is published |
| [`network/`](./network/README.md) | The detector network |
| [`descriptor/`](./descriptor/README.md) | DeDoDe, which describes given keypoints |

## Examples

```python
from image_keypoint import DadParameters, LomaModel, LomaParameters

model = LomaModel.LOMA_B128
detector = DadParameters(descriptor=model.descriptor_model).build_detector()
matcher = LomaParameters(model=model).build_matcher()
matched = matcher.match(detector.detect(query_image), detector.detect(gallery_image))
```
