from enum import Enum


class SearchMethod(Enum):
    """
    Nearest-descriptor search method.

    All three report their results as index and distance arrays; they differ in how the
    search itself is carried out.

    Attributes
    ----------
    BRUTE_FORCE : SearchMethod
        Exact search through ``cv2.BFMatcher``. The default, and the fastest of the
        three for a typical image pair.
    NUMPY : SearchMethod
        Exact search computed as a chunked matrix product in NumPy. Bounds peak memory
        by an explicit block size and breaks distance ties deterministically.
    FLANN : SearchMethod
        Approximate search through ``cv2.FlannBasedMatcher``. Scales to large galleries
        at the cost of exactness.
    """

    BRUTE_FORCE = "brute_force"
    NUMPY = "numpy"
    FLANN = "flann"

    @property
    def is_exact(self) -> bool:
        """
        Whether this backend returns the true nearest neighbours.

        Returns
        -------
        bool
            ``False`` only for FLANN.
        """
        return self is not SearchMethod.FLANN
