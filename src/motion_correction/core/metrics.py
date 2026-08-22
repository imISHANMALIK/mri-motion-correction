"""
metrics.py
===========

WHAT THIS FILE IS FOR
----------------------
Several parts of this project need to answer the question "how different
are these two images?" precisely, instead of just eyeballing two pictures
side by side. This file provides a single class, ``ImageQualityComparator``,
that computes the three standard image-similarity metrics used throughout
the project:

    - **SSIM**  (structural similarity)  -- close to 1.0 means "look alike"
    - **MSE**   (mean squared error)     -- close to 0.0 means "look alike"
    - **NRMSE** (normalized root MSE)    -- close to 0.0 means "look alike"

plus the pixel-wise absolute error map (``|image_a - image_b|``), which
shows exactly *where* in the image the two pictures disagree, not just by
how much on average.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np
from skimage.metrics import mean_squared_error as skimage_mse
from skimage.metrics import normalized_root_mse as skimage_nrmse
from skimage.metrics import structural_similarity as skimage_ssim


@dataclass(frozen=True)
class ImageComparisonResult:
    """Scalar summary of how similar two images are.

    Attributes
    ----------
    ssim : float
        Structural similarity, in [-1, 1]; 1.0 means pixel-identical.
    mse : float
        Mean squared error; 0.0 means pixel-identical.
    nrmse : float
        Root MSE normalized by the images' own scale; 0.0 means
        pixel-identical, and (unlike raw MSE) is comparable across images
        of different overall brightness.
    max_abs_err : float
        The single largest pixel-wise absolute difference anywhere in the
        image -- flags a small but severe localized mismatch that an
        averaged metric like MSE could hide.
    mean_abs_err : float
        The pixel-wise absolute difference, averaged over every pixel.
    """
    ssim: float
    mse: float
    nrmse: float
    max_abs_err: float
    mean_abs_err: float

    def as_dict(self) -> dict:
        return {
            "ssim": self.ssim,
            "mse": self.mse,
            "nrmse": self.nrmse,
            "max_abs_err": self.max_abs_err,
            "mean_abs_err": self.mean_abs_err,
        }


class ImageQualityComparator:
    """Computes similarity metrics between two magnitude images that have
    already been placed on the SAME brightness scale.

    Both input images must be normalized by the SAME shared ``vmax`` before
    being compared (see ``core/display.py``'s ``DisplayNormalizer``) --
    otherwise a metric like SSIM could be fooled by two images that each
    look fine on their own auto-scaled brightness but are not actually
    comparable in absolute terms.
    """

    def compare(
        self,
        image_a: np.ndarray,
        image_b: np.ndarray,
        vmax: float,
    ) -> Tuple[ImageComparisonResult, np.ndarray]:
        """Compare ``image_a`` and ``image_b`` after normalizing both by
        the same ``vmax``.

        Parameters
        ----------
        image_a, image_b : np.ndarray, real or complex, same shape
            The two images to compare. ``np.abs`` is applied internally, so
            complex input is handled automatically.
        vmax : float
            Shared brightness ceiling used to normalize both images before
            comparison (see ``DisplayNormalizer.white_point``).

        Returns
        -------
        (ImageComparisonResult, np.ndarray)
            The scalar metrics, and the full-resolution pixel-wise absolute
            error map (same shape as the inputs), both computed on the
            shared normalized scale.
        """
        a = np.abs(image_a) / (vmax + 1e-10)
        b = np.abs(image_b) / (vmax + 1e-10)

        data_range = max(a.max(), b.max()) - min(a.min(), b.min())
        error_map = np.abs(a - b)

        result = ImageComparisonResult(
            ssim=float(skimage_ssim(a, b, data_range=data_range)),
            mse=float(skimage_mse(a, b)),
            nrmse=float(skimage_nrmse(a, b)),
            max_abs_err=float(error_map.max()),
            mean_abs_err=float(error_map.mean()),
        )
        return result, error_map

    def compare_normalized(
        self,
        normalized_image_a: np.ndarray,
        normalized_image_b: np.ndarray,
    ) -> Tuple[float, float]:
        """Lightweight variant used when the caller has already normalized
        both images to [0, 1] and only needs SSIM + NRMSE (no MSE / error
        map). Assumes ``data_range=1.0`` since both inputs are on [0, 1].

        Returns
        -------
        (ssim, nrmse) : (float, float)
        """
        ssim_value = float(
            skimage_ssim(normalized_image_a, normalized_image_b, data_range=1.0)
        )
        nrmse_value = float(skimage_nrmse(normalized_image_a, normalized_image_b))
        return ssim_value, nrmse_value
