# config

## Overview

YAML presets holding every parameter at its default, one folder per configurable part of
the package that mirrors its code: `detection/` is split into the method families of
[detection/methods/](../detection/methods/README.md), `matching/search/` into the methods
of [matching/search/methods/](../matching/search/methods/README.md), `matching/learned/` holds
the published weights of the learned matchers, and `flow/` into
dense and sparse flow.

A detection preset names the method and its parameters and builds
`DetectionMethodConfig`; a search preset does the same for `SearchMethodConfig`. The
other presets hold the fields of one settings class, one preset per usage mode: matching
float or binary descriptors, fitting a fundamental matrix or a homography, and tracking
with Lucas-Kanade or RLOF. Images, masks and keypoints are data, not configuration, so
they are passed at call time. Copy a preset into an application config to change it.

## Components

| Component | Presets |
| --------- | ------- |
| [detection/scale_invariant/](./detection/scale_invariant) | `sift`, `kaze`, `akaze`, `orb`, `brisk`, each a `DetectionMethodConfig` |
| [detection/segment_test/](./detection/segment_test) | `fast`, `agast` |
| [detection/region/](./detection/region) | `mser`, `simple_blob` |
| [detection/corner_response/](./detection/corner_response) | `harris`, `shi_tomasi` |
| [detection/learned/](./detection/learned) | `aliked`, `disk`, `dad`, and `dad_<descriptor>` for each DeDoDe descriptor |
| [matching/](./matching) | `float_descriptors`, `binary_descriptors`, each a `MatchingParameters` |
| [matching/search/](./matching/search) | `brute_force`, `numpy`, `flann`, each a `SearchMethodConfig` |
| [matching/learned/](./matching/learned) | `light_glue_<keypoints>` and one per LoMa model, each a `LearnedMatchingMethodConfig` |
| [matching/geometry/](./matching/geometry) | `fundamental`, `homography`, each a `GeometricModelFitter` |
| [flow/dense/](./flow/dense) | `farneback`, a `FarnebackParameters` |
| [flow/sparse/](./flow/sparse) | `pyramidal_lucas_kanade`, `rlof`, each a `SparseFlowParameters` |
| [visualization/](./visualization) | `keypoint_drawer`, `match_drawer`, `dense_flow_drawer`, `sparse_flow_drawer` |

## Examples

```yaml
detection:
  method: ORB
  parameters:
    feature_count: 4000
matching:
  descriptor_kind: binary
  search:
    method: flann
    parameters: {checks: 100}
  is_cross_check_enabled: true
```

```python
handler = DictConfigHandler(cfg)
detector = handler.build_dataclass(DetectionMethodConfig, "detection").build_detector()
matcher = KeypointMatcher(parameters=handler.build_dataclass(MatchingParameters, "matching"))
matched = matcher.match(detector.detect(query_image), detector.detect(gallery_image))
```
