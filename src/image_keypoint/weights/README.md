# weights

## Overview

Published weights for the learned detectors and matchers. They are downloaded once, on first
use, and kept in the cache of `model_downloader`. A `weights_path` in the settings of a method
reads a local file instead.

## Components

| Component | Description |
| --------- | ----------- |
| [`weights_loader.py`](./weights_loader.py) | `WeightsLoader`, downloads a file or reads a local one, and returns the part one network needs |
| [`loma_weights.py`](./loma_weights.py) | The LoMa files, which hold a matcher together with its descriptor and are read by both |
