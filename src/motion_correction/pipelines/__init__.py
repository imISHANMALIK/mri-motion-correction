"""
pipelines
=========

One class per research experiment ("Section 1" through "Section 4" from the
original notebooks). Each pipeline class:

    1. Loads exactly the data it needs (via ``io.FastMRIBrainDataset``).
    2. Runs the experiment using the shared building blocks in ``core/``.
    3. Draws and saves every figure the experiment produces (via
       ``visualization.MotionFigurePlotter``).
    4. Prints a short, human-readable summary when it finishes.

Every pipeline exposes exactly one public entry point, ``run()``, so that
``run_pipeline.py`` at the repository root can execute all four end to end
with four identical-looking lines of code.
"""
