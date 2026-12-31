# network

## Overview

The DaD network. The DeDoDe descriptor uses its encoder and decoder too.

## Components

| Component | Description |
| --------- | ----------- |
| [`dad_network.py`](./dad_network.py) | `DadNetwork`, scores per pixel |
| [`vgg_encoder.py`](./vgg_encoder.py) | `VggEncoder`, features at every scale |
| [`coarse_to_fine_decoder.py`](./coarse_to_fine_decoder.py) | `CoarseToFineDecoder`, corrects a coarse map scale by scale |
| [`convolutional_refiner.py`](./convolutional_refiner.py) | `ConvolutionalRefiner`, the correction at one scale |
| [`image_normalization.py`](./image_normalization.py) | `ImageNormalization`, the colour statistics the encoders expect |
