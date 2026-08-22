"""
ground_truth.py
=================

WHAT THIS FILE IS FOR
----------------------
Sections 3 and 4 both need the exact same "ground truth" starting point: a
clean RSS-combined brain image, recomputed BY HAND from the raw per-coil
k-space (rather than simply trusted from the file), and then validated
against the scanner's own finished ``reconstruction_rss`` to make sure the
manual decode/crop/combine pipeline is implemented correctly.

Recomputing it manually (instead of just using the file's own RSS image)
matters because both pipelines need to start from the SAME clean per-coil
images the rest of their comparison depends on -- the file only ever gives
you the already-combined picture, not the coil images that went into it.

This file provides one class, ``GroundTruthReconstructor``, so that logic
exists in exactly one place rather than being copy-pasted between the two
pipelines that need it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from motion_correction.core.coil_combination import CoilCombiner
from motion_correction.core.cropping import CenterCropper
from motion_correction.core.fourier import FourierTransform2D
from motion_correction.io.dataset import SliceKspace


@dataclass(frozen=True)
class GroundTruthResult:
    """The manually-recomputed ground truth, plus the validation evidence
    that it agrees with the scanner's own reconstruction.

    Attributes
    ----------
    clean_coils_full : np.ndarray, complex, shape (n_coils, n_freq, n_phase)
        Every coil's clean complex image, at the full (oversampled) field
        of view -- i.e. BEFORE cropping. Both Section 3's Path A and every
        row of Section 4 start from this array.
    rss_image : np.ndarray, real, shape = reconstruction matrix shape
        The manually recomputed, centre-cropped, RSS-combined ground-truth
        image.
    relative_error : float
        How far ``rss_image`` (after matching fastMRI's arbitrary global
        scale factor) differs from the file's own ``reconstruction_rss``,
        as a fraction of the file image's own norm. Small (<1e-4) confirms
        the manual decode/crop/combine pipeline is implemented correctly.
    scale_factor : float
        The global scale factor used to match ``rss_image`` to the file's
        own reconstruction before computing ``relative_error``.
    """
    clean_coils_full: np.ndarray
    rss_image: np.ndarray
    relative_error: float
    scale_factor: float


class GroundTruthReconstructor:
    """Manually recomputes the ground-truth RSS image from raw per-coil
    k-space, and validates it against the scanner's own reconstruction.
    """

    def __init__(self):
        self._fourier = FourierTransform2D()
        self._cropper = CenterCropper()
        self._combiner = CoilCombiner()

    def reconstruct_and_validate(
        self,
        slice_kspace: SliceKspace,
        file_rss_slice: np.ndarray,
        tolerance: float,
    ) -> GroundTruthResult:
        """Decode every coil, crop to reconstruction space, RSS-combine,
        and check the result against ``file_rss_slice``.

        Parameters
        ----------
        slice_kspace : SliceKspace
            Raw per-coil k-space and scan geometry for one slice.
        file_rss_slice : np.ndarray
            The scanner's own finished RSS reconstruction for the same
            slice, used only to validate the manual recomputation.
        tolerance : float
            Maximum acceptable relative error between the manual and the
            file's own RSS image. Raising above this indicates a bug in
            the crop/FFT convention, not real image content.

        Returns
        -------
        GroundTruthResult

        Raises
        ------
        AssertionError
            If the manual RSS reconstruction disagrees with the file's own
            reconstruction by more than ``tolerance``.
        """
        clean_coils_full = np.array([
            self._fourier.to_image(slice_kspace.kspace[c])
            for c in range(slice_kspace.n_coils)
        ])
        clean_coils_crop = self._cropper.crop(
            clean_coils_full, slice_kspace.geometry.recon_matrix_shape
        )
        rss_image = self._combiner.root_sum_of_squares(clean_coils_crop)

        # fastMRI's own reconstruction carries an arbitrary global scale
        # factor relative to a manually-recomputed one, so the two are
        # matched on scale before measuring how much they disagree.
        scale_factor = np.linalg.norm(file_rss_slice) / np.linalg.norm(rss_image)
        relative_error = (
            np.linalg.norm(file_rss_slice - rss_image * scale_factor)
            / np.linalg.norm(file_rss_slice)
        )

        if relative_error >= tolerance:
            raise AssertionError(
                "Manually recomputed RSS does not match the file's reconstruction_rss "
                f"(relative error {relative_error:.2e} >= tolerance {tolerance:.2e}) -- "
                "check the crop/FFT convention."
            )

        return GroundTruthResult(
            clean_coils_full=clean_coils_full,
            rss_image=rss_image,
            relative_error=relative_error,
            scale_factor=scale_factor,
        )
