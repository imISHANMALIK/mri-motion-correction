"""
plotter.py
===========

WHAT THIS FILE IS FOR
----------------------
A small toolbox of reusable drawing operations that show up over and over
across the four pipelines: "draw one normalized grayscale panel", "draw one
log-magnitude k-space panel", "save this figure to disk and also show it".
Centralizing these means every saved PNG in the project uses the exact same
DPI, background colour, and save/show behaviour, and a pipeline's own code
only has to describe *which* panels go *where* -- not how a panel is drawn.
"""

from __future__ import annotations

import os
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np

from motion_correction.core.display import DisplayNormalizer
from motion_correction.core.fourier import FourierTransform2D


class MotionFigurePlotter:
    """Draws and saves the figures used throughout this project.

    Parameters
    ----------
    display_normalizer : DisplayNormalizer
        Used to convert raw magnitude images into the [0, 1] range every
        grayscale panel is drawn on.
    save_dpi : int
        Resolution (dots per inch) every saved PNG uses.
    """

    def __init__(self, display_normalizer: DisplayNormalizer, save_dpi: int = 150):
        self.display = display_normalizer
        self._save_dpi = save_dpi

    # ------------------------------------------------------------------ #
    #  Single-panel drawing helpers
    # ------------------------------------------------------------------ #

    def draw_image_panel(
        self,
        ax: plt.Axes,
        image: np.ndarray,
        title: str,
        title_color: str = "white",
        vmax: Optional[float] = None,
        fontsize: int = 10,
    ) -> None:
        """Draw one normalized grayscale magnitude image onto ``ax``, with
        the axis ticks/frame hidden (matplotlib convention used for every
        image panel in this project)."""
        ax.imshow(self.display.normalize(image, vmax=vmax), cmap="gray", vmin=0, vmax=1)
        ax.set_title(title, color=title_color, fontsize=fontsize)
        ax.axis("off")

    def draw_kspace_panel(
        self,
        ax: plt.Axes,
        kspace: np.ndarray,
        title: str,
        title_color: str = "white",
        fontsize: int = 10,
        cmap: str = "inferno",
    ) -> None:
        """Draw one log-magnitude k-space image onto ``ax``."""
        ax.imshow(FourierTransform2D.log_magnitude(kspace), cmap=cmap, aspect="auto")
        ax.set_title(title, color=title_color, fontsize=fontsize)
        ax.axis("off")

    def draw_error_map_panel(
        self,
        ax: plt.Axes,
        error_map: np.ndarray,
        title: str,
        fig: Optional[plt.Figure] = None,
        title_color: str = "#ffcc66",
        fontsize: int = 10,
        cmap: str = "inferno",
    ):
        """Draw a pixel-wise absolute error map, with a colorbar if ``fig``
        is supplied."""
        image_handle = ax.imshow(
            error_map, cmap=cmap, vmin=0, vmax=max(float(error_map.max()), 1e-12)
        )
        ax.set_title(title, color=title_color, fontsize=fontsize)
        ax.axis("off")
        if fig is not None:
            fig.colorbar(image_handle, ax=ax, fraction=0.046, pad=0.03)
        return image_handle

    # ------------------------------------------------------------------ #
    #  Save / show
    # ------------------------------------------------------------------ #

    def save(self, fig: plt.Figure, output_path: str, show: bool = True) -> str:
        """Lay out ``fig`` tightly, save it to ``output_path`` using this
        project's shared DPI and dark background colour, optionally display
        it inline (useful in a notebook/interactive context, a no-op
        script context), and return just the filename for logging.

        Parameters
        ----------
        fig : matplotlib Figure
        output_path : str
            Full path (including filename) to save to. The parent
            directory is created if it does not already exist.
        show : bool
            Whether to call ``plt.show()`` afterwards.

        Returns
        -------
        str
            ``os.path.basename(output_path)`` -- handy for building a
            manifest of saved filenames.
        """
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        fig.tight_layout()
        fig.savefig(
            output_path,
            dpi=self._save_dpi,
            bbox_inches="tight",
            facecolor="#0d0d14",
        )
        if show:
            plt.show()
        else:
            plt.close(fig)
        return os.path.basename(output_path)
