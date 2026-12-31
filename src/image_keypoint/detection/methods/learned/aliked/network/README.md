# network

## Overview

The ALIKED network, with the module names of the published weights.

## Components

| Component | Description |
| --------- | ----------- |
| [`aliked_network.py`](./aliked_network.py) | `AlikedNetwork`, the feature map and the score map |
| [`convolution_block.py`](./convolution_block.py) | `ConvolutionBlock`, one stage of the encoder |
| [`deformable_convolution.py`](./deformable_convolution.py) | `DeformableConvolution`, used in the two coarsest stages |
| [`descriptor_head.py`](./descriptor_head.py) | `DescriptorHead`, descriptors at the detected keypoints only |
