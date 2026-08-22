"""
kspace_line_splice.py
========================

WHAT THIS FILE IS FOR
----------------------
Section 4 needs to build k-space arrays that are a MIX of different
sources on different phase-encode columns -- e.g. "take the clean
k-space, but replace just this one state's 80 columns with a
differently-posed re-encoding" (isolating one state's motion), or "start
from all zeros and keep only this state's 80 columns" (that state's own,
heavily undersampled contribution). This file provides the one small class
that performs both of those column-wise operations, so Section 4's
pipeline code reads as "splice these columns in" rather than repeating raw
NumPy fancy-indexing in several places.
"""

from __future__ import annotations

import numpy as np


class KspaceLineSplicer:
    """Column-wise (phase-encode-line-wise) k-space composition.

    Every method here operates on the LAST axis of its input arrays (the
    phase-encode axis), and works unchanged whether that array is a single
    coil's 2-D k-space or a full ``(n_coils, n_freq, n_phase)`` stack --
    the leading coil axis, if present, is left untouched.
    """

    @staticmethod
    def replace_columns(
        base_kspace: np.ndarray,
        replacement_kspace: np.ndarray,
        columns: np.ndarray,
    ) -> np.ndarray:
        """Return a copy of ``base_kspace`` with only ``columns`` replaced
        by the corresponding columns of ``replacement_kspace``.

        Used to isolate one acquisition state's motion against an
        otherwise-clean backdrop: start from the fully-sampled clean
        k-space, and swap in just that state's own re-encoded lines.
        """
        spliced = base_kspace.copy()
        spliced[..., columns] = replacement_kspace[..., columns]
        return spliced

    @staticmethod
    def zero_outside_columns(
        source_kspace: np.ndarray,
        columns: np.ndarray,
    ) -> np.ndarray:
        """Return an array the same shape as ``source_kspace`` that is
        zero everywhere EXCEPT ``columns``, which are copied from
        ``source_kspace`` unchanged.

        Used to build one acquisition state's own, heavily-undersampled
        contribution: only that state's lines are real data, everything
        else is empty. Because different states' column sets are
        disjoint by construction, summing several such zero-elsewhere
        arrays together is mathematically identical to splicing every
        state's lines into one shared k-space matrix.
        """
        result = np.zeros_like(source_kspace)
        result[..., columns] = source_kspace[..., columns]
        return result
