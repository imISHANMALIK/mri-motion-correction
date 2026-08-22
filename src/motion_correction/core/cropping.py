"""
cropping.py
===========

WHAT THIS FILE IS FOR
----------------------
MRI scanners often acquire more k-space than is needed for the final image
("oversampling"), so the raw coil images decoded straight from k-space are
larger than the scanner's own final reconstruction. Before those raw coil
images can be compared against (or combined to match) the finished
reconstruction, they need to be cropped down to the same matrix size, taken
symmetrically from the centre of the field of view (the middle of the image
is where the anatomy of interest sits; the extra oversampled border is
discarded evenly from both edges).

This file provides one class, ``CenterCropper``, for that single operation.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np


class CenterCropper:
    """Crops the last two axes of an array down to a target shape,
    symmetrically about the centre.

    Works unchanged on a single 2-D image or a stack of images (e.g. a
    ``(n_coils, H, W)`` array of coil images) because it always operates on
    the *last two* axes, leaving any leading axes (like "coil number")
    untouched.
    """

    @staticmethod
    def crop(array: np.ndarray, target_shape: Tuple[int, int]) -> np.ndarray:
        """Symmetric centre-crop of ``array``'s last two axes to
        ``target_shape``.

        Parameters
        ----------
        array : np.ndarray
            Any array whose last two dimensions are (height, width).
        target_shape : (int, int)
            The (height, width) to crop down to. Must be no larger than the
            input's own (height, width).

        Returns
        -------
        np.ndarray
            A view into ``array`` with the last two axes cropped to
            ``target_shape``. Leading axes are left exactly as they were.
        """
        height, width = array.shape[-2:]
        target_height, target_width = target_shape

        row_start = (height - target_height) // 2
        col_start = (width - target_width) // 2

        return array[..., row_start:row_start + target_height,
                          col_start:col_start + target_width]
