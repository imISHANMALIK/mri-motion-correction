"""
motion_sampler.py
==================

WHAT THIS FILE IS FOR
----------------------
This is the class that actually draws a random head pose for a given
severity level. It is deliberately separate from ``RigidMotionModel``
(which only knows how to *apply* a pose, not how to *choose* one) and from
``MotionSeverityTable`` (which only describes the severity bands, not how
to sample from them) -- each class here has exactly one job.

WHY RANDOM, NOT FIXED
-----------------------
Real, uncorrected head motion is a random process, not a fixed number
(Zaitsev et al. 2015). Motion-artifact simulation frameworks in the
literature (Shaw et al. 2020, IEEE TMI) generate the corrupting pose at
each point as a freshly-drawn, zero-mean random transform for exactly this
reason: sampling a *fresh* pose every time a "Moderate" motion is needed
mimics the fact that a "Moderate" head position in real life is a
distribution of plausible positions, not one single deterministic spot.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from motion_correction.config import MotionSeverityLevel


@dataclass(frozen=True)
class MotionPose:
    """One realized (rotation, translation) pose sampled from a severity
    level's Gaussian distribution.

    Attributes
    ----------
    rotation_deg : float
        Sampled in-plane rotation, in degrees.
    translation_x_px, translation_y_px : float
        Sampled translation, in pixels, in the x and y directions.
    """
    rotation_deg: float
    translation_x_px: float
    translation_y_px: float

    def as_tuple(self):
        """``(rotation_deg, translation_x_px, translation_y_px)`` -- the
        argument order :meth:`RigidMotionModel.apply` expects."""
        return (self.rotation_deg, self.translation_x_px, self.translation_y_px)


class GaussianMotionSampler:
    """Draws fresh ``MotionPose`` realizations from a severity level's
    zero-mean Gaussian distribution.

    Parameters
    ----------
    pixel_spacing_mm : float
        Millimetres per pixel for the scan being simulated, used to convert
        each level's translation sigma (given in millimetres in
        ``config.py``) into pixels before sampling.
    rng : np.random.Generator, optional
        The random number generator to draw from. If not given, a fresh,
        unseeded generator is created. Pass a seeded
        ``np.random.default_rng(seed)`` for a reproducible run -- the
        sampling is still genuinely random, the seed only fixes *which*
        random sequence comes out, so re-running with the same seed
        reproduces the same figures.
    """

    def __init__(self, pixel_spacing_mm: float, rng: np.random.Generator | None = None):
        self._pixel_spacing_mm = pixel_spacing_mm
        self._rng = rng if rng is not None else np.random.default_rng()

    def sample(self, level: MotionSeverityLevel) -> MotionPose:
        """Draw ONE fresh realization of (rotation, translation_x,
        translation_y) from independent zero-mean Gaussians for ``level``.

        Calling this twice for the same ``level`` will (almost certainly)
        return two different poses -- that is the entire point of modelling
        motion as a distribution rather than a fixed value.
        """
        sigma_translation_px = level.sigma_trans_mm / self._pixel_spacing_mm

        rotation_deg = self._rng.normal(0.0, level.sigma_rot_deg)
        translation_x_px = self._rng.normal(0.0, sigma_translation_px)
        translation_y_px = self._rng.normal(0.0, sigma_translation_px)

        return MotionPose(rotation_deg, translation_x_px, translation_y_px)
