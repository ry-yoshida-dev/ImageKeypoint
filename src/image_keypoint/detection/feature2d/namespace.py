from __future__ import annotations

import cv2


class OpenCVNamespace:
    """
    Attribute lookup that spans the two namespaces OpenCV spreads features across.

    OpenCV 5.0 moved BRISK, KAZE, AKAZE, AGAST and BRIEF out of the top-level ``cv2``
    namespace into ``cv2.xfeatures2d``, taking their factory functions and their
    enumeration constants with them, and some wheels omit ``xfeatures2d`` entirely.
    Every lookup of an OpenCV feature name goes through here so that a build without
    the module reports which name is missing rather than failing at import time.
    """

    @staticmethod
    def attribute(name: str, label: str) -> object:
        """
        Find an attribute in ``cv2`` or ``cv2.xfeatures2d``.

        Parameters
        ----------
        name : str
            Attribute name to look up in both namespaces.
        label : str
            Human-readable name of the feature, used in the error message.

        Returns
        -------
        object
            The attribute, from whichever namespace provides it.

        Raises
        ------
        RuntimeError
            If neither namespace provides ``name``.
        """
        found = getattr(cv2, name, None)
        if found is None:
            extra_module = getattr(cv2, "xfeatures2d", None)
            found = getattr(extra_module, name, None)
        if found is None:
            raise RuntimeError(
                f"{label} is unavailable in this OpenCV build (cv2 {cv2.__version__}). "
                f"Neither cv2.{name} nor cv2.xfeatures2d.{name} exists. Install a build "
                "that ships the opencv_contrib xfeatures2d module, or select a "
                "different DetectionMethod."
            )
        return found

    @staticmethod
    def constant(name: str, label: str) -> int:
        """
        Find an integer enumeration constant in ``cv2`` or ``cv2.xfeatures2d``.

        Parameters
        ----------
        name : str
            Constant name to look up in both namespaces.
        label : str
            Human-readable name of the option, used in the error message.

        Returns
        -------
        int
            Value of the constant.

        Raises
        ------
        RuntimeError
            If neither namespace provides ``name``.
        TypeError
            If the resolved attribute is not an integer.
        """
        value = OpenCVNamespace.attribute(name, label)
        if not isinstance(value, int):
            raise TypeError(f"{name} must be an integer constant, got {type(value).__name__}")
        return value
