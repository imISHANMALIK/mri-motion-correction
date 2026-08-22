"""
motion_trajectory.py
======================

WHAT THIS FILE IS FOR
----------------------
Sections 1-3 of this project each apply exactly ONE motion pose to an
entire slice. Real acquisitions are often longer than that: the head can
hold several *different* poses over the course of collecting one slice's
k-space lines (e.g. a 4-shot interleaved acquisition). Section 4 models
that scenario, and this file provides the class that builds the sequence of
poses -- one per acquisition "state" -- that Section 4 then applies.

THE MODEL: A RANDOM WALK
--------------------------
Instead of picking each state's pose independently, the poses are built as
a random walk: state 1 is one small random step away from perfect
stillness, state 2 is one more small random step away from state 1's pose,
and so on. This mimics a head gradually drifting further over time, which
is a more physically realistic trajectory than teleporting between
unrelated poses -- a real patient's head does not jump discontinuously from
one position to an unrelated one between shots.
"""

from __future__ import annotations

from typing import List

import numpy as np

from motion_correction.core.motion_sampler import MotionPose


class RandomWalkMotionTrajectory:
    """Generates one rigid-body pose per acquisition state, as a random
    walk starting from perfect stillness.

    Parameters
    ----------
    rotation_step_sigma_deg : float
        Standard deviation of each step's rotation increment, in degrees.
    translation_step_sigma_px : float
        Standard deviation of each step's translation increment (applied
        independently to x and y), in pixels.
    seed : int
        Seed for the random walk's random number generator, so a given
        trajectory can be exactly reproduced.
    """

    def __init__(
        self,
        rotation_step_sigma_deg: float,
        translation_step_sigma_px: float,
        seed: int,
    ):
        self._rotation_step_sigma_deg = rotation_step_sigma_deg
        self._translation_step_sigma_px = translation_step_sigma_px
        self._seed = seed

    def generate(self, n_states: int) -> List[MotionPose]:
        """Build ``n_states`` poses, each one random step further from the
        pose before it (the first state's "previous pose" is true
        stillness: 0 degrees, 0 px, 0 px).

        No state is pinned to the zero-motion pose by construction -- the
        zero-motion condition is only ever used separately, as a reference
        to compare against (see ``pipelines/section4_interleaved_motion``).

        Parameters
        ----------
        n_states : int
            How many poses (acquisition states) to generate.

        Returns
        -------
        list of MotionPose
            One pose per state, in acquisition order.
        """
        rng = np.random.default_rng(self._seed)

        poses: List[MotionPose] = []
        rotation_deg, translation_x_px, translation_y_px = 0.0, 0.0, 0.0

        for _ in range(n_states):
            rotation_deg += rng.normal(0.0, self._rotation_step_sigma_deg)
            translation_x_px += rng.normal(0.0, self._translation_step_sigma_px)
            translation_y_px += rng.normal(0.0, self._translation_step_sigma_px)
            poses.append(MotionPose(rotation_deg, translation_x_px, translation_y_px))

        return poses

    @staticmethod
    def zero_motion_reference(n_states: int) -> List[MotionPose]:
        """Return ``n_states`` poses all pinned to exactly zero motion.

        Used as a sanity-check reference: if every state is forced to the
        identity pose, every pipeline route in Section 4 must collapse
        back to the untouched ground-truth image exactly (up to
        floating-point noise). This is NOT a random walk -- it is a fixed,
        deterministic set of poses, independent of any trajectory seed.
        """
        return [MotionPose(0.0, 0.0, 0.0) for _ in range(n_states)]
