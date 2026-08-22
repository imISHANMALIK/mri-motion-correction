#!/usr/bin/env python3
"""
run_pipeline.py
=================

WHAT THIS SCRIPT IS FOR
-------------------------
This is the single command that runs the ENTIRE MRI motion-simulation
project, end to end, with no manual steps in between:

    python run_pipeline.py

It builds each of the four experiment pipelines (one class per research
"Section", defined in ``src/motion_correction/pipelines/``) with its
default settings, and calls ``.run()`` on each in order. Every pipeline
prints a short progress log as it works and saves its figures into
``outputs/section_1/`` through ``outputs/section_4/`` -- identical
locations and filenames to what the original research notebooks produced,
so this script is a drop-in, fully automated replacement for manually
opening each notebook and choosing "Kernel -> Restart & Run All".

WHY A SCRIPT INSTEAD OF NOTEBOOKS
------------------------------------
A notebook can be left "stuck" partway through if a cell is skipped or run
out of order. A plain script always runs top to bottom, in one process,
with no way to silently skip a step -- exactly the "runs end to end,
nothing stuck in the middle" behaviour this project needs.

HOW TO RUN JUST ONE SECTION
------------------------------
Import the pipeline class you want directly, e.g.:

    from motion_correction.config import Section1Config
    from motion_correction.pipelines.section1_image_space_motion import (
        Section1ImageSpaceMotionPipeline,
    )
    Section1ImageSpaceMotionPipeline(Section1Config()).run()

HOW TO CHANGE SETTINGS
-------------------------
Every pipeline's behaviour is controlled by a small settings object from
``motion_correction/config.py`` (which slice to use, the random seed, the
motion severity levels, etc). Construct one with different values and pass
it to the pipeline's constructor instead of using the defaults below.
"""

import os
import sys

# Make the `src/` layout importable without requiring an editable install
# (e.g. `pip install -e .`) -- this repo intentionally ships as plain
# source, so the one thing this script does before anything else is put
# `src/` on the Python import path.
_REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
_SRC_DIR = os.path.join(_REPO_ROOT, "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from motion_correction.config import (  # noqa: E402
    Section1Config,
    Section2Config,
    Section3Config,
    Section4Config,
)
from motion_correction.pipelines.section1_image_space_motion import (  # noqa: E402
    Section1ImageSpaceMotionPipeline,
)
from motion_correction.pipelines.section2_percoil_kspace_motion import (  # noqa: E402
    Section2PerCoilKspacePipeline,
)
from motion_correction.pipelines.section3_path_validation import (  # noqa: E402
    Section3PathValidationPipeline,
)
from motion_correction.pipelines.section4_interleaved_motion import (  # noqa: E402
    Section4InterleavedMotionPipeline,
)


def main() -> None:
    """Run all four pipelines, in order, with default settings.

    If any pipeline raises an exception (e.g. a data-validation check
    fails), the script stops immediately and reports which section failed
    -- it never silently continues past a broken stage.
    """
    pipelines = [
        Section1ImageSpaceMotionPipeline(Section1Config()),
        Section2PerCoilKspacePipeline(Section2Config()),
        Section3PathValidationPipeline(Section3Config()),
        Section4InterleavedMotionPipeline(Section4Config()),
    ]

    for pipeline in pipelines:
        try:
            pipeline.run()
        except Exception as error:
            print(f"\n❌ {pipeline.SECTION_TITLE} FAILED: {error}")
            raise

    print(f"\n{'=' * 78}\n  ALL SECTIONS COMPLETE\n{'=' * 78}")


if __name__ == "__main__":
    main()
