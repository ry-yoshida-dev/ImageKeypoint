# network

## Overview

Layers that LightGlue and LoMa share.

## Components

| Component | Description |
| --------- | ----------- |
| [`attention_layer.py`](./attention_layer.py) | One layer: attention within each image, then between the two |
| [`self_attention.py`](./self_attention.py) | `SelfAttention`, within one image |
| [`cross_attention.py`](./cross_attention.py) | `CrossAttention`, between the images |
| [`feed_forward.py`](./feed_forward.py) | `FeedForward`, merges what attention returned into the features |
| [`position_encoding.py`](./position_encoding.py) | `PositionEncoding`, rotary encoding of the keypoint positions |
| [`match_assignment.py`](./match_assignment.py) | `MatchAssignment`, the probability of every pair |
| [`mutual_matches.py`](./mutual_matches.py) | `MutualMatches`, the pairs that are each other's best |
