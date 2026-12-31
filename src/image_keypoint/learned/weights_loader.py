from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import torch
from model_downloader import ModelDownloader, ModelWeights
from model_loader.state_dict import StateDictLoader


@dataclass(frozen=True)
class WeightsLoader:
    """
    Downloads the published weights of a network once, or reads a local file instead.

    Downloads are cached and verified against their SHA-256, and files are read as tensors
    only, so loading them runs no code of theirs.

    Attributes
    ----------
    downloader : ModelDownloader
        Downloader with its cache folder and use policy.
    """

    downloader: ModelDownloader = field(default_factory=ModelDownloader)

    def load(
        self,
        weights: ModelWeights,
        local_path: str | None = None,
        *,
        state_key: str | None = None,
        prefix: str = "",
        is_legacy_format_allowed: bool = False,
    ) -> dict[str, torch.Tensor]:
        """
        Read the parameters of one network.

        Parameters
        ----------
        weights : ModelWeights
            Published weights, downloaded when ``local_path`` is ``None``.
        local_path : str | None
            File of the same layout to read instead, such as fine-tuned weights.
        state_key : str | None
            Key the parameters are nested under in the file, or ``None``.
        prefix : str
            Start of the parameter names to keep, which is removed from them. Files that
            hold several networks tell them apart by it.
        is_legacy_format_allowed : bool
            Whether the file may be in the format of PyTorch before 1.6.

        Returns
        -------
        dict[str, torch.Tensor]
            Parameters by name, on the CPU.

        Raises
        ------
        ValueError
            If no parameter starts with ``prefix``.
        """
        if local_path is None:
            path = self.downloader.download(weights).weights_path
        else:
            path = Path(local_path).expanduser()
        state = StateDictLoader(
            state_key=state_key,
            is_state_key_required=state_key is not None,
            is_legacy_format_allowed=is_legacy_format_allowed,
        ).load(path)
        parameters = {
            name.removeprefix(prefix): value
            for name, value in state.items()
            if name.startswith(prefix)
        }
        if not parameters:
            raise ValueError(f"{path} holds no parameters starting with {prefix!r}")
        return parameters
