"""
Weights of ALIKED (Zhao et al., 2023).

Files: ``models`` of https://github.com/Shiaoming/ALIKED, pinned to a commit. License: BSD-3-Clause.
"""

from __future__ import annotations

from file_downloader import RemoteFile, UrlSource
from license_kit import License, WorkOrigin
from model_downloader import ModelCatalog, ModelWeights, WeightFormat

_DIRECTORY = (
    "https://raw.githubusercontent.com/Shiaoming/ALIKED/"
    "683d7c65197395c0b3f01ebe76e1084a27e73a65/models"
)


def _weights(name: str, sha256: str, size_bytes: int) -> ModelWeights:
    return ModelWeights(
        name=name,
        files=(
            RemoteFile(
                filename=f"{name}.pth",
                sources=(UrlSource(url=f"{_DIRECTORY}/{name}.pth"),),
                sha256=sha256,
                size_bytes=size_bytes,
            ),
        ),
        weight_format=WeightFormat.PICKLE,
        weights_license=License.BSD_3_CLAUSE,
        origin=WorkOrigin(
            authors="Xiaoming Zhao, Xingming Wu, Weihai Chen, Peter C. Y. Chen, Qingsong Xu and "
            "Zhengguo Li",
            project_url="https://github.com/Shiaoming/ALIKED",
        ),
    )


ALIKED_CATALOG = ModelCatalog(
    weights=(
        _weights(
            "aliked-t16",
            sha256="56782336919db220144a884e710e2b6af13b3b8f8da15b915a239078ab471085",
            size_bytes=794859,
        ),
        _weights(
            "aliked-n16",
            sha256="5be8704840ed662d9d8c561bf7279c222092674e7eb05fd0feab94899e9d82f2",
            size_bytes=2738091,
        ),
        _weights(
            "aliked-n16rot",
            sha256="ddf3abbf38e86f6a74540d214e1a9712c54b2d8551abc864542199f2347d7332",
            size_bytes=2738325,
        ),
        _weights(
            "aliked-n32",
            sha256="055283fd1624d3ab46a05c3b617b1a79a3f28d1f551737eef2d653e8c8232890",
            size_bytes=3946667,
        ),
    )
)
"""Published weights by the value of `AlikedModel`."""
