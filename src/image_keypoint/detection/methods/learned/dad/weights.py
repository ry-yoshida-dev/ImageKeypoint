"""
Weights of DaD (Edstedt et al., 2025).

Files: release ``v0.1.0`` of https://github.com/Parskatt/dad. License: MIT.
"""

from __future__ import annotations

from file_downloader import RemoteFile, UrlSource
from license_kit import License, WorkOrigin
from model_downloader import ModelCatalog, ModelWeights, WeightFormat


def _weights(name: str, sha256: str, size_bytes: int) -> ModelWeights:
    url = f"https://github.com/Parskatt/dad/releases/download/v0.1.0/{name}.pth"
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
        weights_license=License.MIT,
        origin=WorkOrigin(
            authors="Johan Edstedt, Georg Bökman, Mårten Wadenbäck and Michael Felsberg",
            project_url="https://github.com/Parskatt/dad",
        ),
    )


DAD_CATALOG = ModelCatalog(
    weights=(
        _weights(
            "dad",
            sha256="7d827844649faf5213ba97e7adb43e16b936dd3d11ab2d0fc0d602c67fae781f",
            size_bytes=26075286,
        ),
        _weights(
            "dad_light",
            sha256="08521117ddcd8b6b0088c6f48aca8019506e39b1d025e23875c91a23a781847a",
            size_bytes=26087290,
        ),
        _weights(
            "dad_dark",
            sha256="69ac16e2c067d83c4e1159e61de0a343977e4db75b29055c24de448e7aadaee9",
            size_bytes=26087092,
        ),
    )
)
"""Published weights by the value of `DadModel`."""
