"""
style.py
=========

WHAT THIS FILE IS FOR
----------------------
Every figure in this project uses the same dark, high-contrast colour
theme. Rather than repeating the same ``plt.rcParams.update({...})`` block
at the top of four different notebooks, this file defines it once as a
class method that any pipeline can call before it starts plotting.
"""

from __future__ import annotations

import matplotlib.pyplot as plt


class DarkPlotStyle:
    """Applies (and centralizes) this project's dark matplotlib theme."""

    #: Background colour for the whole figure.
    FIGURE_FACE_COLOR = "#0d0d14"
    #: Background colour for individual axes.
    AXES_FACE_COLOR = "#131320"

    @classmethod
    def apply(cls) -> None:
        """Set the shared dark theme as matplotlib's global rcParams.
        Call this once, near the start of a pipeline's ``run()`` method,
        before any figure is created."""
        plt.rcParams.update({
            "figure.facecolor": cls.FIGURE_FACE_COLOR,
            "axes.facecolor": cls.AXES_FACE_COLOR,
            "axes.edgecolor": "#334466",
            "axes.labelcolor": "white",
            "xtick.color": "#aaaaaa",
            "ytick.color": "#aaaaaa",
            "text.color": "white",
            "grid.color": "#2a2a40",
            "font.family": "DejaVu Sans",
        })
