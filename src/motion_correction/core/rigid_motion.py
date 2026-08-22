"""
rigid_motion.py
===============

WHAT THIS FILE IS FOR
----------------------
This file contains the single most important piece of physics in the whole
project: the model of what "the patient's head moved" actually does to a
2-D image. Every other class in this codebase either feeds an image into
this model, or measures how much damage the model's output did.

THE MODEL, IN PLAIN LANGUAGE
------------------------------
A patient's head moving during a scan is modeled as one **rigid-body**
motion: the whole picture rotates by some angle about its centre, and then
slides (translates) by some (x, y) amount. Nothing stretches, warps, or
deforms -- exactly like sliding and turning a photograph on a table.

We implement that as: rotate first, then translate. Both operations use
**wrap-around padding**: any content that rotates or slides out past one
edge of the image reappears on the opposite edge, instead of leaving a
black/empty region behind. Because the brain sits centred in the field of
view, the content that wraps in from the opposite edge is always background
(air, scanner noise floor) -- never anatomy -- so this never corrupts the
brain itself. This choice matters later: without it, a black wedge would
appear at the edge of every rotated/shifted image, which is not what real
motion artifacts look like and would bias any pixel-wise comparison between
a moved and an unmoved image.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import rotate as scipy_rotate
from scipy.ndimage import shift as scipy_shift


class RigidMotionModel:
    """Applies a single rigid-body motion (one rotation + one translation)
    to a 2-D image.

    Works transparently on real-valued images (e.g. an RSS-combined
    magnitude picture) and complex-valued images (e.g. a single coil's raw
    complex image) alike. For complex input, the real and imaginary parts
    are rotated/shifted independently and then recombined, because the
    underlying `scipy.ndimage` routines only understand real-valued arrays.
    """

    #: Cubic-spline interpolation order, used for both the rotation and the
    #: translation. Order 3 gives smooth results with no visible blocking,
    #: which matters because the corrupted image is compared pixel-by-pixel
    #: against other images later on.
    INTERPOLATION_ORDER = 3

    #: Wrap-around boundary handling -- see the module docstring above for
    #: why this, rather than zero-fill, is the right choice here.
    BOUNDARY_MODE = "wrap"

    def apply(
        self,
        image: np.ndarray,
        rotation_deg: float,
        translation_x_px: float,
        translation_y_px: float,
    ) -> np.ndarray:
        """Rotate ``image`` about its centre, then translate it.

        Parameters
        ----------
        image : np.ndarray
            2-D array, real or complex. Any extra leading axes are not
            supported -- call this once per 2-D slice/coil.
        rotation_deg : float
            In-plane rotation, in degrees, applied first.
        translation_x_px, translation_y_px : float
            Translation in pixels, applied after the rotation. ``x`` moves
            along the array's last axis (columns), ``y`` along the first
            axis of the 2-D slice (rows).

        Returns
        -------
        np.ndarray
            The moved image, same shape and dtype family (real stays real,
            complex stays complex) as the input.
        """
        if np.iscomplexobj(image):
            return self._apply_to_complex(
                image, rotation_deg, translation_x_px, translation_y_px
            )
        return self._apply_to_real(
            image, rotation_deg, translation_x_px, translation_y_px
        )

    # ------------------------------------------------------------------ #
    #  Internal helpers
    # ------------------------------------------------------------------ #

    def _apply_to_real(
        self,
        image: np.ndarray,
        rotation_deg: float,
        translation_x_px: float,
        translation_y_px: float,
    ) -> np.ndarray:
        rotated = scipy_rotate(
            image,
            rotation_deg,
            reshape=False,
            order=self.INTERPOLATION_ORDER,
            mode=self.BOUNDARY_MODE,
        )
        return scipy_shift(
            rotated,
            [translation_y_px, translation_x_px],
            order=self.INTERPOLATION_ORDER,
            mode=self.BOUNDARY_MODE,
        )

    def _apply_to_complex(
        self,
        image: np.ndarray,
        rotation_deg: float,
        translation_x_px: float,
        translation_y_px: float,
    ) -> np.ndarray:
        # scipy.ndimage's rotate/shift only understand real-valued arrays,
        # so the real and imaginary channels are moved independently and
        # then recombined into one complex array.
        moved_real = self._apply_to_real(
            image.real, rotation_deg, translation_x_px, translation_y_px
        )
        moved_imag = self._apply_to_real(
            image.imag, rotation_deg, translation_x_px, translation_y_px
        )
        return moved_real + 1j * moved_imag
