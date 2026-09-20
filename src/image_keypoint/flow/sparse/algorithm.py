from enum import Enum


class SparseFlowAlgorithm(Enum):
    """
    Tracker used to follow keypoints between two frames.

    Attributes
    ----------
    PYRAMIDAL_LUCAS_KANADE : SparseFlowAlgorithm
        ``cv2.calcOpticalFlowPyrLK``, on grayscale frames. The standard choice.
    RLOF : SparseFlowAlgorithm
        ``cv2.optflow.calcOpticalFlowSparseRLOF``, on colour frames. More robust to
        illumination change, and slower. Needs the opencv_contrib ``optflow`` module.
    """

    PYRAMIDAL_LUCAS_KANADE = "pyramidal_lucas_kanade"
    RLOF = "rlof"

    @property
    def is_color_required(self) -> bool:
        """
        Whether the tracker needs three-channel frames.

        Returns
        -------
        bool
            ``True`` only for RLOF, which uses colour to model illumination change.
        """
        return self is SparseFlowAlgorithm.RLOF
