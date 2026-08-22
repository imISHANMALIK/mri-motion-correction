"""
display.py
===========

WHAT THIS FILE IS FOR
----------------------
MRI images typically have a few extremely bright pixels (e.g. fat or fluid)
that would otherwise dominate a plot's color scale and make the rest of the
brain look flat and grey. This file provides a single, small class that
normalizes a magnitude image into the [0, 1] range in a way that is
consistent across every figure in this project, so brightness always means
the same thing from one saved PNG to the next.
"""

from __future__ import annotations

import numpy as np


class DisplayNormalizer:
    """Clips the brightest outlier pixels of a magnitude image, then scales
    the result to [0, 1] for consistent, comparable display.

    Parameters
    ----------
    percentile_clip : float
        Pixel intensities above this percentile are treated as the new
        "white point" before scaling. For example, 99.5 means the
        brightest 0.5% of pixels are clipped to white.
    """

    def __init__(self, percentile_clip: float = 99.5):
        self._percentile_clip = percentile_clip

    def normalize(self, image: np.ndarray, vmax: float | None = None) -> np.ndarray:
        """Take the magnitude of ``image``, clip it, and scale to [0, 1].

        Parameters
        ----------
        image : np.ndarray, real or complex
            The image to normalize. ``np.abs`` is applied first, so complex
            input is handled automatically.
        vmax : float, optional
            If given, this fixed brightness ceiling is used instead of
            computing one from ``image``'s own percentile. Pass the SAME
            ``vmax`` when displaying several images side by side (e.g. a
            ground truth and a corrupted version of it) so that "brighter"
            genuinely means brighter, rather than each image being
            independently auto-scaled to its own brightest pixel.

        Returns
        -------
        np.ndarray, shape same as ``image``, values in [0, 1]
        """
        magnitude = np.abs(image)
        white_point = vmax if vmax is not None else np.percentile(magnitude, self._percentile_clip)
        return np.clip(magnitude / (white_point + 1e-10), 0, 1)

    def white_point(self, image: np.ndarray) -> float:
        """Compute (but do not apply) the brightness ceiling for ``image``,
        so it can be reused as the shared ``vmax`` for several other images
        (see :meth:`normalize`)."""
        return float(np.percentile(np.abs(image), self._percentile_clip))
