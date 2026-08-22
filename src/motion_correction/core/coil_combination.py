"""
coil_combination.py
=====================

WHAT THIS FILE IS FOR
----------------------
An MRI scanner listens to the body's signal with several separate receiver
coils at once (this dataset has one clean image per coil). Each coil "sees"
the anatomy with its own sensitivity pattern -- brighter where it is
physically closer, dimmer further away -- so no single coil's image is the
final picture. They must be combined into one image.

This file provides the one combination method used throughout the project:
**root-sum-of-squares (RSS)**, the standard, coil-sensitivity-agnostic way
to combine multi-coil MRI images: square every coil's magnitude, sum across
coils, then take the square root.
"""

from __future__ import annotations

import numpy as np


class CoilCombiner:
    """Combines a stack of per-coil complex images into one real-valued
    image using root-sum-of-squares (RSS).
    """

    @staticmethod
    def root_sum_of_squares(coil_images: np.ndarray) -> np.ndarray:
        """RSS-combine coil images across axis 0 (the coil axis).

        Parameters
        ----------
        coil_images : np.ndarray, shape (n_coils, H, W), real or complex
            One image per receiver coil.

        Returns
        -------
        np.ndarray, shape (H, W), real, non-negative
            ``sqrt(sum_over_coils(|coil_image|^2))`` -- the standard RSS
            reconstruction.
        """
        return np.sqrt(np.sum(np.abs(coil_images) ** 2, axis=0))
