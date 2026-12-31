"""
Weights of DISK (Tyszkiewicz, Fua and Trulls, 2020).

Files: https://github.com/cvlab-epfl/disk, pinned to a commit. License: Apache-2.0.
"""

from __future__ import annotations

from file_downloader import RemoteFile, UrlSource
from license_kit import License, WorkOrigin
from model_downloader import ModelCatalog, ModelWeights, WeightFormat

_DIRECTORY = (
    "https://raw.githubusercontent.com/cvlab-epfl/disk/8dc6d4d65b47210f629e21ad1fbfb56944b11696"
)


def _weights(name: str, filename: str, sha256: str) -> ModelWeights:
    return ModelWeights(
        name=name,
        files=(
            RemoteFile(
                filename=filename,
                sources=(UrlSource(url=f"{_DIRECTORY}/{filename}"),),
                sha256=sha256,
                size_bytes=4375832,
            ),
        ),
        weight_format=WeightFormat.PICKLE,
        weights_license=License.APACHE_2_0,
        origin=WorkOrigin(
            authors="Michał Tyszkiewicz, Pascal Fua and Eduard Trulls",
            project_url="https://github.com/cvlab-epfl/disk",
        ),
    )


DISK_CATALOG = ModelCatalog(
    weights=(
        _weights(
            "disk_depth",
            "depth-save.pth",
            sha256="9c2ee4ded238892dfa51569941372601e35e4a74aa6f84ea80053d2ab1c07abe",
        ),
        _weights(
            "disk_epipolar",
            "epipolar-save.pth",
            sha256="6e0cf5df4abab1fddbf0b62325647c9a6f387453b28c4b986542b7dabda972ee",
        ),
    )
)
"""Published weights by the value of `DiskModel`."""
