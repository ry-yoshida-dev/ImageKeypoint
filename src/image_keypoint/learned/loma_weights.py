"""
Weights of LoMa, each file holding a matcher together with the detector and descriptor it reads.

Files: release ``loma`` of https://github.com/davnords/storage. Code and weights:
https://github.com/davnords/LoMa, MIT License.
"""

from __future__ import annotations

from typing import ClassVar

from file_downloader import RemoteFile, UrlSource
from license_kit import License, WorkOrigin
from model_downloader import ModelCatalog, ModelWeights, WeightFormat


def _weights(name: str, filename: str, sha256: str, size_bytes: int) -> ModelWeights:
    url = f"https://github.com/davnords/storage/releases/download/loma/{filename}"
    return ModelWeights(
        name=name,
        files=(
            RemoteFile(
                filename=filename,
                sources=(UrlSource(url=url),),
                sha256=sha256,
                size_bytes=size_bytes,
            ),
        ),
        weight_format=WeightFormat.PICKLE,
        weights_license=License.MIT,
        origin=WorkOrigin(
            authors="The LoMa authors", project_url="https://github.com/davnords/LoMa"
        ),
    )


class LomaWeights:
    """
    The published LoMa files, read by the matcher and by the DeDoDe descriptor.

    Attributes
    ----------
    CATALOG : ModelCatalog
        One entry per matcher, by the value of `LomaModel`.
    DESCRIPTOR_PREFIX : str
        Start of the names of the descriptor's parameters in every file.
    """

    CATALOG: ClassVar[ModelCatalog] = ModelCatalog(
        weights=(
            _weights(
                "loma_b64",
                "loma_B64.pth",
                sha256="bd977b672e9ae92f7acbc346acb93c6d71a0ca73dad6a29a2680f8bd28cb5cc5",
                size_bytes=51514446,
            ),
            _weights(
                "loma_b128",
                "loma_B128.pth",
                sha256="b509cb295b543e6eae37dea76185e805c4e87ff7e35e0a84cad301be1b5984fc",
                size_bytes=127498077,
            ),
            _weights(
                "loma_b",
                "loma_B.pt",
                sha256="3a38824391e22b33bb3e10377c7736243fd8a2fbf1561446e7e133e497c35758",
                size_bytes=757888113,
            ),
            _weights(
                "loma_l",
                "loma_L.pth",
                sha256="d0ae981176d935c5fec0dabe48334fb841c7d6348ae609560d1aae79628e12b9",
                size_bytes=900193437,
            ),
            _weights(
                "loma_g",
                "loma_G.pth",
                sha256="9d925dc9861fb8e52489a1d2d2354780d5d38e34cbe0c6b10830d0ebe6055941",
                size_bytes=1467366125,
            ),
            _weights(
                "loma_r",
                "loma_R.pth",
                sha256="ade1379fb52143da65c36730f24b69eaa49618bb277890c6d2a0fb1630d33d67",
                size_bytes=757905869,
            ),
            _weights(
                "commercial_loma_b",
                "commercial_loma_B.pt",
                sha256="aa7a11127734de4d52334edb3a9daf697441fcb572f83132be859f1d9cd1dc8a",
                size_bytes=757887713,
            ),
            _weights(
                "commercial_loma_l",
                "commercial_loma_L.pt",
                sha256="1aa406eb912ca8541c7bfdf67a8a928fd34e49d7d96d2821ac9f13f9b3312497",
                size_bytes=900184365,
            ),
            _weights(
                "commercial_loma_g",
                "commercial_loma_G.pt",
                sha256="19011672677fac782692038b8c3ef5307f38028d510537b391abdb4a3df638d7",
                size_bytes=1467369109,
            ),
        )
    )
    DESCRIPTOR_PREFIX: ClassVar[str] = "_descriptor."
