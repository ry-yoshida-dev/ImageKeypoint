"""
Weights of LightGlue (Lindenberger, Sarlin and Pollefeys, 2023).

Files: release ``v0.1_arxiv`` of https://github.com/cvg/LightGlue. License: Apache-2.0. The
weights for SuperPoint are left out, as SuperPoint itself is not freely licensed.
"""

from __future__ import annotations

from file_downloader import RemoteFile, UrlSource
from license_kit import License, WorkOrigin
from model_downloader import ModelCatalog, ModelWeights, WeightFormat


def _weights(name: str, sha256: str, size_bytes: int) -> ModelWeights:
    url = f"https://github.com/cvg/LightGlue/releases/download/v0.1_arxiv/{name}.pth"
    return ModelWeights(
        name=name,
        files=(
            RemoteFile(
                filename=f"{name}.pth",
                sources=(UrlSource(url=url),),
                sha256=sha256,
                size_bytes=size_bytes,
            ),
        ),
        weight_format=WeightFormat.PICKLE,
        weights_license=License.APACHE_2_0,
        origin=WorkOrigin(
            authors="Philipp Lindenberger, Paul-Edouard Sarlin and Marc Pollefeys",
            project_url="https://github.com/cvg/LightGlue",
        ),
    )


LIGHT_GLUE_CATALOG = ModelCatalog(
    weights=(
        _weights(
            "aliked_lightglue",
            sha256="d975e965b105311a6143194852297dff4f02aea5cc2e10cecfed966ca0e22503",
            size_bytes=47632827,
        ),
        _weights(
            "disk_lightglue",
            sha256="b5b21d47ea24f2c5e501aec9c91b9716e4c8c3429a4dc1e615c133c4c9378335",
            size_bytes=47631405,
        ),
        _weights(
            "sift_lightglue",
            sha256="5b52b8d9982d43532dc042606b346bb9594c9f5a4bd6f64362c63866287b4ac0",
            size_bytes=47632573,
        ),
    )
)
"""Published weights by the value of `LightGlueModel`."""
