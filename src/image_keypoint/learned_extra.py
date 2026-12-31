from __future__ import annotations

from importlib.util import find_spec
from typing import ClassVar


class LearnedExtra:
    """
    The optional dependencies of the learned detectors and matchers.

    The rest of the package runs without them, so they are only looked for when a learned
    method is used. PyTorch is not among them, as ImageTools always installs it.
    """

    MODULES: ClassVar[tuple[str, ...]] = (
        "torchvision",
        "inference_engine",
        "model_downloader",
        "model_loader",
    )

    @staticmethod
    def is_installed() -> bool:
        """
        Whether every package of the extra is installed.

        Returns
        -------
        bool
            ``True`` when learned methods can be used.
        """
        return all(find_spec(name) is not None for name in LearnedExtra.MODULES)

    @staticmethod
    def require() -> None:
        """
        Check that the packages of the extra are installed.

        Raises
        ------
        ImportError
            If any of them is missing.
        """
        missing = [name for name in LearnedExtra.MODULES if find_spec(name) is None]
        if missing:
            raise ImportError(
                "learned keypoint methods need the packages of the 'learned' extra: install "
                f"image-keypoint[learned]. Missing: {', '.join(missing)}"
            )
