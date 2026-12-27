# flann

## Overview

Approximate nearest-descriptor search through `cv2.FlannBasedMatcher`: randomised k-d trees for float descriptors and hash tables for binary ones.

## Components

| Component | Description |
| --------- | ----------- |
| [`parameter.py`](./parameter.py) | `FlannSearchParameters`, the index and search settings |
| [`searcher.py`](./searcher.py) | `FlannKnnSearcher`, the searcher |
