"""Your ArUco detector for the Lab 7 camera."""

from __future__ import annotations

from typing import TYPE_CHECKING

import cv2

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray


def detect_markers(
    image: NDArray[np.uint8],
    dictionary_name: str,
) -> tuple[list[int], list[NDArray[np.float32]]]:
    """Find the ArUco markers in one camera frame.

    Inputs:
        ``image`` is a BGR array of shape (height, width, 3).
        ``dictionary_name`` names an OpenCV dictionary such as DICT_4X4_50.
        The caller validates the image and dictionary before calling you.

    Return:
        Two lists containing Python integer IDs and corresponding OpenCV
        corner arrays of shape (1, 4, 2). Sort by ID and keep each marker's
        corners with its ID. Return ([], []) when no marker is visible.
        Return any ID the dictionary recognises. The caller looks up labels.
    """
    aruco = cv2.aruco
    dictionary = aruco.getPredefinedDictionary(getattr(aruco, dictionary_name))
    if hasattr(aruco, "ArucoDetector"):
        detector = aruco.ArucoDetector(dictionary)
        corners, ids, _ = detector.detectMarkers(image)
    else:
        corners, ids, _ = aruco.detectMarkers(image, dictionary)

    if ids is None:
        return [], []

    marker_ids = ids.ravel()
    order = marker_ids.argsort(kind="stable")
    return marker_ids[order].tolist(), [corners[index] for index in order]
