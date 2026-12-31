# network

## Overview

The DISK U-Net, with the module names of the published weights.

## Components

| Component | Description |
| --------- | ----------- |
| [`disk_network.py`](./disk_network.py) | `DiskNetwork`, the U-Net |
| [`convolution.py`](./convolution.py) | `GatedConvolution`, the unit every block is made of |
| [`up_block.py`](./up_block.py) | `UpBlock`, one step of the decoder |
