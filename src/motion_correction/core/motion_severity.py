"""
motion_severity.py
===================

WHAT THIS FILE IS FOR
----------------------
Turns the list of ``MotionSeverityLevel`` settings objects (defined in
``config.py``) into a small, queryable table -- the class-based equivalent
of the ``level_df = pd.DataFrame(MOTION_LEVELS)`` line that appeared near
the top of every original notebook.

Keeping this as its own class (rather than a bare DataFrame built inline)
means the "convert millimetres to pixels using this scan's own pixel
spacing" logic lives in exactly one place and is unit-tested by construction
-- every pipeline asks this class for the pixel-space sigma instead of
repeating the division itself.
"""

from __future__ import annotations

from typing import Sequence

import pandas as pd

from motion_correction.config import MotionSeverityLevel


class MotionSeverityTable:
    """A read-only table of motion severity bands, with a helper to convert
    each band's translation sigma from millimetres into pixels.

    Parameters
    ----------
    levels : sequence of MotionSeverityLevel
        The severity bands to hold, in display order (typically the six
        ``STANDARD_MOTION_SEVERITY_LEVELS`` from ``config.py``).
    pixel_spacing_mm : float
        Millimetres per pixel for the scan these levels will be applied to.
        Read from the scanner's own ISMRMRD header (see
        ``io/header_parser.py``) rather than assumed, so a "2 px" shift
        always means the same real-world distance across every pipeline.
    """

    def __init__(self, levels: Sequence[MotionSeverityLevel], pixel_spacing_mm: float):
        self._levels = tuple(levels)
        self._pixel_spacing_mm = pixel_spacing_mm

    @property
    def levels(self) -> Sequence[MotionSeverityLevel]:
        """The severity bands, in order."""
        return self._levels

    @property
    def pixel_spacing_mm(self) -> float:
        """Millimetres per pixel for the scan this table was built for."""
        return self._pixel_spacing_mm

    def sigma_translation_px(self, level: MotionSeverityLevel) -> float:
        """Convert one level's translation sigma from millimetres to pixels
        using this scan's own pixel spacing."""
        return level.sigma_trans_mm / self._pixel_spacing_mm

    def to_dataframe(self) -> pd.DataFrame:
        """Render the table as a pandas DataFrame (name, sigma_rot_deg,
        sigma_trans_mm, sigma_trans_px) -- handy for printing/inspection,
        exactly like the notebooks used to display ``level_df``."""
        rows = [
            {
                "name": level.name,
                "sigma_rot_deg": level.sigma_rot_deg,
                "sigma_trans_mm": level.sigma_trans_mm,
                "sigma_trans_px": self.sigma_translation_px(level),
            }
            for level in self._levels
        ]
        return pd.DataFrame(rows)

    def __iter__(self):
        return iter(self._levels)

    def __len__(self) -> int:
        return len(self._levels)
