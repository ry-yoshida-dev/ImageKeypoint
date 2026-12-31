# light_glue

## Overview

LightGlue ([Lindenberger et al., 2023](https://arxiv.org/abs/2306.13643)). Easy pairs of images
finish early: the network stops once enough keypoints are settled, and drops keypoints that have
no match. `stopping_confidence` and `pruning_confidence` control this, and `null` turns it off.

SIFT keypoints must be detected with `descriptor_normalization=SiftDescriptorNormalization.ROOT`.

## Components

| Component | Description |
| --------- | ----------- |
| [`matcher.py`](./matcher.py) | `LightGlueMatcher` |
| [`parameter.py`](./parameter.py) | `LightGlueParameters` |
| [`model.py`](./model.py) | `LightGlueModel`, the weights for each kind of keypoint |
| [`weights.py`](./weights.py) | Where each file is published |
| [`network.py`](./network.py) | `LightGlueNetwork`, the layers with early stopping and pruning |
| [`keypoint_set.py`](./keypoint_set.py) | `KeypointSet`, the keypoints still in play and their original rows |
| [`token_confidence.py`](./token_confidence.py) | `TokenConfidence`, tells which keypoints are settled |
