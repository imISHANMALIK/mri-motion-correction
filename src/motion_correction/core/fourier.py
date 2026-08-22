"""
fourier.py
==========

WHAT THIS FILE IS FOR
----------------------
An MRI scanner does not record a picture directly. It records "k-space" --
a grid of raw frequency measurements. The picture you actually look at is
obtained by taking a 2-D Fourier transform of that k-space data. To turn a
picture back into k-space (for example, after moving it to simulate motion
happening mid-scan), you run the transform in the opposite direction.

This file wraps that one pair of operations -- image-to-k-space and
k-space-to-image -- in a single class, ``FourierTransform2D``, so every
pipeline in this project shares one implementation instead of re-defining
``ift2``/``ft2`` four separate times, as the original notebooks did.
"""

from __future__ import annotations

import numpy as np


class FourierTransform2D:
    """Centred 2-D Fourier transform pair between k-space and image space.

    "Centred" means the zero-frequency (DC) component is shifted to sit in
    the middle of the array both before and after the transform, which is
    the convention MRI k-space data is normally stored and displayed in.
    Without the centering shifts, the image would come out split into four
    quadrant-swapped tiles.

    This class has no internal state -- both methods are pure functions of
    their input array. It is written as a class (rather than two bare
    functions) purely to group the "encode" and "decode" halves of the same
    physical operation under one readable name, matching how a research
    codebase documents a transform as a single reusable component.
    """

    @staticmethod
    def to_image(kspace: np.ndarray) -> np.ndarray:
        """Inverse FFT: k-space (frequency x phase-encode) -> complex image.

        Parameters
        ----------
        kspace : np.ndarray, complex
            2-D raw k-space data for one coil.

        Returns
        -------
        np.ndarray, complex
            The corresponding complex-valued image. Take ``np.abs(...)`` of
            the result to get a viewable magnitude image.
        """
        return np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(kspace)))

    @staticmethod
    def to_kspace(image: np.ndarray) -> np.ndarray:
        """Forward FFT: complex image -> k-space (frequency x phase-encode).

        This is the exact mathematical inverse of :meth:`to_image`. It is
        used whenever a picture has been modified in image space (e.g. moved
        to simulate motion) and needs to be re-encoded back into raw
        scanner data, as if that motion had happened during acquisition.

        Parameters
        ----------
        image : np.ndarray, complex
            2-D complex-valued coil image.

        Returns
        -------
        np.ndarray, complex
            The corresponding k-space array, same shape as the input.
        """
        return np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(image)))

    @staticmethod
    def log_magnitude(kspace: np.ndarray) -> np.ndarray:
        """Log-scaled magnitude of a complex k-space array, for display.

        Raw k-space has an enormous dynamic range (a few very bright pixels
        near the centre, everything else tiny), so plotting it directly
        with a linear color scale shows almost nothing. ``log1p(|k|)``
        compresses that range into something a human can actually see.
        """
        return np.log1p(np.abs(kspace))
