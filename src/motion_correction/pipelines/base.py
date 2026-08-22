"""
base.py
========

WHAT THIS FILE IS FOR
----------------------
Defines ``BasePipeline``, the shared parent class for every Section 1-4
pipeline. It holds the small amount of behaviour every pipeline needs
regardless of what experiment it runs: applying the shared plot style once,
keeping a running list of saved output filenames, and printing a consistent
"pipeline finished" banner at the end. Putting this in one base class means
each concrete pipeline's own file can stay focused purely on its own
science, not on bookkeeping.
"""

from __future__ import annotations

import abc
import datetime
from typing import Any, Dict, List

from motion_correction.core.display import DisplayNormalizer
from motion_correction.visualization.plotter import MotionFigurePlotter
from motion_correction.visualization.style import DarkPlotStyle


class BasePipeline(abc.ABC):
    """Common scaffolding shared by every experiment pipeline in this
    project.

    Concrete subclasses must:
        - set ``SECTION_TITLE`` to a human-readable name, e.g.
          ``"Section 1 -- Image-Space Rigid Motion"``.
        - implement :meth:`run`, returning a dictionary of the pipeline's
          key results (used both for printing a summary and for any
          downstream code that wants to inspect what happened without
          re-parsing print statements).
    """

    #: Human-readable name printed in the pipeline's banners. Override in
    #: every subclass.
    SECTION_TITLE: str = "Unnamed Section"

    def __init__(self, config: Any):
        self.config = config
        self._plotter = MotionFigurePlotter(
            display_normalizer=DisplayNormalizer(config.display.percentile_clip)
        )
        self._saved_filenames: List[str] = []
        DarkPlotStyle.apply()

    @abc.abstractmethod
    def run(self) -> Dict[str, Any]:
        """Execute the full pipeline end to end: load data, run the
        experiment, save every figure, and return a results dictionary.
        Must be implemented by every concrete pipeline subclass.
        """
        raise NotImplementedError

    # ------------------------------------------------------------------ #
    #  Shared bookkeeping helpers used by every subclass
    # ------------------------------------------------------------------ #

    def _record_saved_file(self, filename: str) -> None:
        """Remember one more saved output filename, for the closing
        summary banner."""
        self._saved_filenames.append(filename)
        print(f"\U0001F4BE Saved: {filename}")

    def _print_start_banner(self) -> None:
        print(f"\n{'=' * 78}\n  {self.SECTION_TITLE}\n{'=' * 78}")

    def _print_completion_banner(self, extra_lines: List[str]) -> None:
        """Print the "pipeline finished" summary every original notebook
        ended its last cell with: a timestamp, a few pipeline-specific
        summary lines, and the full list of saved output files.

        Parameters
        ----------
        extra_lines : list of str
            Pipeline-specific summary lines (slice index, number of
            severities, seeds used, headline metrics, etc.) to print
            between the timestamp and the file list.
        """
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        print(f"\n\U0001F3C1 Pipeline complete -- {timestamp}")
        for line in extra_lines:
            print(f"   {line}")
        print(f"\n   \U0001F4C1 Saved outputs ({self.config.output_dir}):")
        for filename in self._saved_filenames:
            print(f"      {filename}")
